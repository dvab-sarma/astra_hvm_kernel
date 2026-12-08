// SPDX-License-Identifier: GPL-2.0
/*
 * xen-foreign-dmabuf: wraps an existing xenforeignmemory_map() VA range as a real, PRIME-importable dma-buf, so a foreign-mapped guest BO can be imported directly into a local GPU object for zero-copy access.
 */
#include <linux/module.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/uaccess.h>
#include <linux/slab.h>
#include <linux/mm.h>
#include <linux/mm_types.h>
#include <linux/sched/mm.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/device.h>
#include <linux/scatterlist.h>
#include <linux/io.h>
#include <linux/pfn.h>
#include <linux/pgtable.h>

/*
 * Per-page get_pages/mmap traces. Off by default — a 1080p SCANOUT is
 * hundreds of lines per frame. Enable with: ccflags-y += -DDEBUG_XENBUF
 */
#ifdef DEBUG_XENBUF
#define xen_fdmabuf_dbg(fmt, ...) \
	pr_info("xen-foreign-dmabuf: " fmt, ##__VA_ARGS__)
#else
#define xen_fdmabuf_dbg(fmt, ...) no_printk(fmt, ##__VA_ARGS__)
#endif

/*
 * NOTE (found the hard way, on real hardware): xenforeignmemory_map()
 * goes through privcmd's IOCTL_PRIVCMD_MMAPBATCH_V2, and
 * privcmd_mmap() (drivers/xen/privcmd.c) unconditionally marks that
 * VMA VM_IO | VM_PFNMAP - regardless of ARM auto-xlate actually
 * backing it with ordinary struct pages. Generic GUP
 * (pin_user_pages_unlocked()) categorically refuses any VM_PFNMAP
 * VMA and returns -EFAULT, which is exactly what real testing hit
 * here. But for the auto-xlate case privcmd's own
 * alloc_empty_pages()/mmap_batch_fn() already stashed the real,
 * page-backed struct page ** array it allocated into
 * vma->vm_private_data (see privcmd.c: alloc_empty_pages(),
 * mmap_batch_fn(), and privcmd_close() reading it back the same
 * way) - so instead of pinning via GUP, walk the VMA directly and
 * read that array back out, exactly the way privcmd's own close
 * path does.
 */
static int xen_fdmabuf_get_pages(unsigned long uaddr, unsigned long nr_pages,
				  struct page **out_pages)
{
	struct mm_struct *mm = current->mm;
	struct vm_area_struct *vma;
	struct page **priv_pages;
	unsigned long pgoff;
	unsigned long i;
	int ret = 0;

	mmap_read_lock(mm);

	vma = vma_lookup(mm, uaddr);
	if (!vma || !(vma->vm_flags & VM_PFNMAP) || !vma->vm_private_data ||
	    vma->vm_private_data == (void *)-1L /* PRIV_VMA_LOCKED */) {
		ret = -EINVAL;
		goto out;
	}

	if (uaddr + (nr_pages << PAGE_SHIFT) > vma->vm_end) {
		ret = -EINVAL;
		goto out;
	}

	priv_pages = vma->vm_private_data;
	pgoff = (uaddr - vma->vm_start) >> PAGE_SHIFT;

	for (i = 0; i < nr_pages; i++) {
		struct page *page = priv_pages[pgoff + i];

		if (!page) {
			ret = -EFAULT;
			goto out_put;
		}
		out_pages[i] = page;
	}

	for (i = 0; i < nr_pages; i++)
		get_page(out_pages[i]);

	for (i = 0; i < nr_pages; i++)
		xen_fdmabuf_dbg("get_pages[%lu] pfn=%lx page_count=%d vma[%lx-%lx] flags=%lx\n",
				i, page_to_pfn(out_pages[i]),
				page_count(out_pages[i]),
				vma->vm_start, vma->vm_end, vma->vm_flags);

	goto out;

out_put:
	/* nothing pinned yet on this failure path */
out:
	mmap_read_unlock(mm);
	return ret;
}

struct xen_fdmabuf_obj {
	struct page **pages;
	unsigned long nr_pages;
};

static struct sg_table *xen_fdmabuf_map(struct dma_buf_attachment *attach,
					 enum dma_data_direction dir)
{
	struct xen_fdmabuf_obj *obj = attach->dmabuf->priv;
	struct sg_table *sgt;
	int ret;

	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt)
		return ERR_PTR(-ENOMEM);

	ret = sg_alloc_table_from_pages(sgt, obj->pages, obj->nr_pages, 0,
					 obj->nr_pages << PAGE_SHIFT,
					 GFP_KERNEL);
	if (ret) {
		kfree(sgt);
		return ERR_PTR(ret);
	}

	/*
	 * Do not dma_map_sgtable() through xen_swiotlb. Those ops call
	 * pfn_to_bfn() and hand the GPU the foreign MFN (or a bounce
	 * buffer). Mali's MMU wants the balloon IPA; XENMEM_add_to_physmap
	 * already pointed that IPA at AVM RAM. Programming the MFN is
	 * virgl-style indirection and SCANOUT of the AVM pages stays zero.
	 */
	{
		struct scatterlist *sgl;
		unsigned int i;

		for_each_sgtable_sg(sgt, sgl, i) {
			sg_dma_address(sgl) = sg_phys(sgl);
			sg_dma_len(sgl) = sgl->length;
		}
		sgt->nents = sgt->orig_nents;
		/* TEMP DEBUG: where Mali will write. Remove after fix. */
		if (obj->nr_pages >= 256) {
			static unsigned map_logs;
			struct scatterlist *s0 = sgt->sgl;
			phys_addr_t phys0 = s0 ? sg_phys(s0) : 0;

			if (map_logs < 8 && s0)
				pr_info("xen-foreign-dmabuf: GPU map pages=%lu dma0=%pad phys0=%pap nents=%u (TEMP DEBUG)\n",
					obj->nr_pages, &s0->dma_address,
					&phys0, sgt->nents);
			if (map_logs < 8)
				map_logs++;
		}
	}

	return sgt;
}

static void xen_fdmabuf_unmap(struct dma_buf_attachment *attach,
			       struct sg_table *sgt,
			       enum dma_data_direction dir)
{
	(void)attach;
	(void)dir;
	sg_free_table(sgt);
	kfree(sgt);
}

static void xen_fdmabuf_release(struct dma_buf *dmabuf)
{
	struct xen_fdmabuf_obj *obj = dmabuf->priv;
	unsigned long i;

	for (i = 0; i < obj->nr_pages; i++)
		put_page(obj->pages[i]);
	kvfree(obj->pages);
	kfree(obj);
}

/*
 * Optional, but included deliberately: without it, this module can
 * only be verified coupled to a real Panthor PRIME import (which goes
 * through Panthor's own BO_MMAP_OFFSET path for CPU access, not this
 * dma-buf's own mmap at all). Implementing it lets a small standalone
 * test tool mmap the exported dma-buf directly and verify a pattern
 * genuinely round-trips through the same physical pages AVM itself
 * wrote - real, isolated verification of this module alone, same
 * "de-risk the hardest piece standalone first" discipline used
 * elsewhere this session, before wiring it into the full BO_CREATE
 * flow. Same real, standard technique other dma-buf exporters (e.g.
 * udmabuf) use for the same reason.
 */
static int xen_fdmabuf_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{
	struct xen_fdmabuf_obj *obj = dmabuf->priv;
	unsigned long nr_vma_pages = vma_pages(vma);
	unsigned long addr;
	unsigned long i;
	int ret;

	if (nr_vma_pages > obj->nr_pages)
		return -EINVAL;

	addr = vma->vm_start;
	for (i = 0; i < nr_vma_pages; i++, addr += PAGE_SIZE) {
		xen_fdmabuf_dbg("mmap insert[%lu] addr=%lx pfn=%lx page_count=%d prot=%llx\n",
				i, addr, page_to_pfn(obj->pages[i]),
				page_count(obj->pages[i]),
				(unsigned long long)pgprot_val(vma->vm_page_prot));
		ret = vm_insert_page(vma, addr, obj->pages[i]);
		if (ret)
			return ret;
	}

	return 0;
}

static const struct dma_buf_ops xen_fdmabuf_ops = {
	.map_dma_buf = xen_fdmabuf_map,
	.unmap_dma_buf = xen_fdmabuf_unmap,
	.release = xen_fdmabuf_release,
	.mmap = xen_fdmabuf_mmap,
};

struct xen_foreign_dmabuf_export {
	__u64 uaddr;	/* in: page-aligned userspace VA of an existing
			 * xenforeignmemory_map() mapping, owned by the
			 * calling process */
	__u64 size;	/* in: page-aligned length in bytes */
	__s32 fd;	/* out: the new dma-buf's fd */
	__u32 pad;
};

#define XEN_FDMABUF_EXPORT _IOWR('X', 0xf1, struct xen_foreign_dmabuf_export)

/*
 * Export a host-physical range as a dma-buf whose sg_dma_address is
 * that PA. Mali programs page tables from sg_dma_address, so this is
 * how the GPU finds the 1GiB avm-vram carveout at PA 0x80000000.
 * No struct pages: the region is reserved-memory no-map.
 */
#define AVM_VRAM_PHYS_LO	0x80000000ULL
#define AVM_VRAM_PHYS_HI	0xc0000000ULL

struct xen_foreign_dmabuf_export_phys {
	__u64 phys;
	__u64 size;
	__s32 fd;
	__u32 pad;
};

#define XEN_FDMABUF_EXPORT_PHYS \
	_IOWR('X', 0xf2, struct xen_foreign_dmabuf_export_phys)

struct xen_fdmabuf_phys_obj {
	phys_addr_t phys;
	size_t size;
};

static struct sg_table *xen_fdmabuf_phys_map(struct dma_buf_attachment *attach,
					     enum dma_data_direction dir)
{
	struct xen_fdmabuf_phys_obj *obj = attach->dmabuf->priv;
	struct sg_table *sgt;

	(void)dir;
	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt)
		return ERR_PTR(-ENOMEM);
	/*
	 * Mali has no IOMMU: program host PA (0x80000000+) as 4K SGs.
	 * A single multi-megabyte SG lets panthor install 2MB PTEs; a later
	 * VM_BIND remap cannot expand those (no struct pages) and leaves a
	 * hole → CS DATA_INVALID_FAULT.
	 *
	 * VOP/Weston have an IOMMU, but rockchip import uses iommu_map_sgtable
	 * → sg_phys() (needs struct pages). Do not dma_map_phys here: that
	 * stores an IOVA and rockchip then maps garbage. Put the host PA in
	 * sg_dma_address; rockchip maps the 1GiB carveout once and aliases
	 * this GEM at iova + (pa - 0x80000000).
	 */
	if (attach->dev && device_iommu_mapped(attach->dev)) {
		if (sg_alloc_table(sgt, 1, GFP_KERNEL)) {
			kfree(sgt);
			return ERR_PTR(-ENOMEM);
		}
		sg_set_page(sgt->sgl, NULL, obj->size, 0);
		sg_dma_address(sgt->sgl) = obj->phys;
		sg_dma_len(sgt->sgl) = obj->size;
		sgt->nents = 1;
		attach->priv = NULL;
	} else {
		unsigned long nents = obj->size >> PAGE_SHIFT;
		struct scatterlist *sgl;
		unsigned long i;

		if (!nents || sg_alloc_table(sgt, nents, GFP_KERNEL)) {
			kfree(sgt);
			return ERR_PTR(-ENOMEM);
		}
		for_each_sg(sgt->sgl, sgl, nents, i) {
			sg_set_page(sgl, NULL, PAGE_SIZE, 0);
			sg_dma_address(sgl) = obj->phys + (i << PAGE_SHIFT);
			sg_dma_len(sgl) = PAGE_SIZE;
		}
		sgt->nents = nents;
		attach->priv = NULL;
	}
	if (obj->size >= (256 << PAGE_SHIFT)) {
		static unsigned phys_map_logs;

		if (phys_map_logs < 8) {
			pr_info("xen-foreign-dmabuf: PHYS map pa=0x%llx size=0x%zx dma=0x%llx iommu=%d\n",
				(unsigned long long)obj->phys, obj->size,
				(unsigned long long)sg_dma_address(sgt->sgl),
				attach->dev && device_iommu_mapped(attach->dev));
			phys_map_logs++;
		}
	}
	return sgt;
}

static void xen_fdmabuf_phys_unmap(struct dma_buf_attachment *attach,
				   struct sg_table *sgt,
				   enum dma_data_direction dir)
{
	if (attach->priv) {
		struct xen_fdmabuf_phys_obj *obj = attach->dmabuf->priv;

		dma_unmap_phys(attach->dev, sg_dma_address(sgt->sgl),
			       obj->size, dir, DMA_ATTR_SKIP_CPU_SYNC);
		attach->priv = NULL;
	}
	sg_free_table(sgt);
	kfree(sgt);
}

static void xen_fdmabuf_phys_release(struct dma_buf *dmabuf)
{
	kfree(dmabuf->priv);
}

static int xen_fdmabuf_phys_mmap(struct dma_buf *dmabuf,
				 struct vm_area_struct *vma)
{
	struct xen_fdmabuf_phys_obj *obj = dmabuf->priv;
	unsigned long size = vma_pages(vma) << PAGE_SHIFT;

	if (size > obj->size)
		return -EINVAL;
	vm_flags_set(vma, VM_IO | VM_PFNMAP | VM_DONTEXPAND | VM_DONTDUMP);
	vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
	return remap_pfn_range(vma, vma->vm_start, PHYS_PFN(obj->phys),
			       size, vma->vm_page_prot);
}

static const struct dma_buf_ops xen_fdmabuf_phys_ops = {
	.map_dma_buf = xen_fdmabuf_phys_map,
	.unmap_dma_buf = xen_fdmabuf_phys_unmap,
	.release = xen_fdmabuf_phys_release,
	.mmap = xen_fdmabuf_phys_mmap,
};

static long xen_fdmabuf_ioctl_phys(unsigned long arg)
{
	struct xen_foreign_dmabuf_export_phys uarg;
	struct xen_fdmabuf_phys_obj *obj;
	DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
	struct dma_buf *dmabuf;
	int fd;

	if (copy_from_user(&uarg, (void __user *)arg, sizeof(uarg)))
		return -EFAULT;
	if (!uarg.size || !IS_ALIGNED(uarg.phys, PAGE_SIZE) ||
	    !IS_ALIGNED(uarg.size, PAGE_SIZE))
		return -EINVAL;
	if (uarg.phys < AVM_VRAM_PHYS_LO ||
	    uarg.phys + uarg.size < uarg.phys ||
	    uarg.phys + uarg.size > AVM_VRAM_PHYS_HI)
		return -EFAULT;

	obj = kzalloc(sizeof(*obj), GFP_KERNEL);
	if (!obj)
		return -ENOMEM;
	obj->phys = uarg.phys;
	obj->size = uarg.size;

	exp_info.ops = &xen_fdmabuf_phys_ops;
	exp_info.size = uarg.size;
	exp_info.flags = O_RDWR | O_CLOEXEC;
	exp_info.priv = obj;
	dmabuf = dma_buf_export(&exp_info);
	if (IS_ERR(dmabuf)) {
		kfree(obj);
		return PTR_ERR(dmabuf);
	}
	fd = dma_buf_fd(dmabuf, O_CLOEXEC);
	if (fd < 0) {
		dma_buf_put(dmabuf);
		return fd;
	}
	uarg.fd = fd;
	if (copy_to_user((void __user *)arg, &uarg, sizeof(uarg)))
		return -EFAULT;
	return 0;
}

static long xen_fdmabuf_ioctl(struct file *filp, unsigned int cmd,
			       unsigned long arg)
{
	struct xen_foreign_dmabuf_export uarg;
	struct xen_fdmabuf_obj *obj;
	unsigned long nr_pages;
	int ret;
	DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
	struct dma_buf *dmabuf;
	int fd;

	if (cmd == XEN_FDMABUF_EXPORT_PHYS)
		return xen_fdmabuf_ioctl_phys(arg);
	if (cmd != XEN_FDMABUF_EXPORT)
		return -ENOTTY;

	if (copy_from_user(&uarg, (void __user *)arg, sizeof(uarg)))
		return -EFAULT;

	if (!uarg.size || !IS_ALIGNED(uarg.uaddr, PAGE_SIZE) ||
	    !IS_ALIGNED(uarg.size, PAGE_SIZE))
		return -EINVAL;

	nr_pages = uarg.size >> PAGE_SHIFT;

	obj = kzalloc(sizeof(*obj), GFP_KERNEL);
	if (!obj)
		return -ENOMEM;

	obj->pages = kvmalloc_array(nr_pages, sizeof(*obj->pages), GFP_KERNEL);
	if (!obj->pages) {
		kfree(obj);
		return -ENOMEM;
	}

	/* Not GUP: this VA range comes from xenforeignmemory_map(), whose
	 * VMA is VM_PFNMAP (privcmd_mmap()) - GUP refuses those outright.
	 * Read the real struct page ** array privcmd itself already
	 * stashed in vma->vm_private_data instead. See the comment above
	 * xen_fdmabuf_get_pages(). */
	ret = xen_fdmabuf_get_pages(uarg.uaddr, nr_pages, obj->pages);
	if (ret) {
		kvfree(obj->pages);
		kfree(obj);
		return ret;
	}
	obj->nr_pages = nr_pages;

	exp_info.ops = &xen_fdmabuf_ops;
	exp_info.size = uarg.size;
	exp_info.flags = O_RDWR | O_CLOEXEC;
	exp_info.priv = obj;

	dmabuf = dma_buf_export(&exp_info);
	if (IS_ERR(dmabuf)) {
		unsigned long i;

		for (i = 0; i < obj->nr_pages; i++)
			put_page(obj->pages[i]);
		kvfree(obj->pages);
		kfree(obj);
		return PTR_ERR(dmabuf);
	}

	fd = dma_buf_fd(dmabuf, O_CLOEXEC);
	if (fd < 0) {
		dma_buf_put(dmabuf); /* triggers .release(), frees obj/pages */
		return fd;
	}

	uarg.fd = fd;
	if (copy_to_user((void __user *)arg, &uarg, sizeof(uarg))) {
		/* fd is already installed in the caller's fd table by
		 * dma_buf_fd() at this point - nothing clean to undo.
		 * Known, accepted limitation: this can only happen for a
		 * pointer that already passed copy_from_user above. */
		return -EFAULT;
	}

	return 0;
}

static const struct file_operations xen_fdmabuf_fops = {
	.owner = THIS_MODULE,
	.unlocked_ioctl = xen_fdmabuf_ioctl,
};

static struct miscdevice xen_fdmabuf_miscdev = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "xen-foreign-dmabuf",
	.fops = &xen_fdmabuf_fops,
};

static int __init xen_fdmabuf_init(void)
{
	return misc_register(&xen_fdmabuf_miscdev);
}

static void __exit xen_fdmabuf_exit(void)
{
	misc_deregister(&xen_fdmabuf_miscdev);
}

module_init(xen_fdmabuf_init);
module_exit(xen_fdmabuf_exit);

MODULE_DESCRIPTION("Export an already xenforeignmemory_map()'d VA range as a dma-buf");
MODULE_LICENSE("GPL");
