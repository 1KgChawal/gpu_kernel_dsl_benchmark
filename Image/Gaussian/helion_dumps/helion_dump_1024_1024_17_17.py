# Output code written to: /tmp/torchinductor_vikash/bq/cbqgenuzne2t5dqzkzv5hthdgvs47n7ty4uhgzg34ghsj7cddpt3.py
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch._inductor.runtime import triton_helpers
from helion.runtime import default_launcher as _default_launcher

@triton.jit
def _helion_conv2d_kernel(img, filt, out, _BLOCK_SIZE_0: tl.constexpr, _BLOCK_SIZE_1: tl.constexpr):
    # src[Gaussian_helion.py:20]: for tile_y, tile_x in hl.tile([H, W]):
    num_blocks_0 = tl.cdiv(1024, _BLOCK_SIZE_0)
    pid_0 = tl.program_id(0) % num_blocks_0
    pid_1 = tl.program_id(0) // num_blocks_0
    offset_0 = pid_0 * _BLOCK_SIZE_0
    indices_0 = (offset_0 + tl.arange(0, _BLOCK_SIZE_0)).to(tl.int32)
    offset_1 = pid_1 * _BLOCK_SIZE_1
    indices_1 = (offset_1 + tl.arange(0, _BLOCK_SIZE_1)).to(tl.int32)
    mask_1 = indices_1 < 1024
    # src[Gaussian_helion.py:21]: acc = hl.zeros([tile_y, tile_x], dtype=torch.int32)
    acc = tl.full([_BLOCK_SIZE_0, _BLOCK_SIZE_1], 0, tl.int32)
    # src[Gaussian_helion.py:23]: for ry in range(R):
    # src[Gaussian_helion.py:24]:     for rx in range(S):
    # src[Gaussian_helion.py:25]:         sy = tile_y + ry - halo_y
    # src[Gaussian_helion.py:23-38]: ...
    for offset_2 in tl.range(0, 17, loop_unroll_factor=1, disallow_acc_multi_buffer=False, flatten=False):
        acc_copy = acc
        acc = acc_copy
        # src[Gaussian_helion.py:24]: for rx in range(S):
        # src[Gaussian_helion.py:25]:     sy = tile_y + ry - halo_y
        # src[Gaussian_helion.py:26]:     sx = tile_x + rx - halo_x
        # src[Gaussian_helion.py:24-38]: ...
        for offset_3 in tl.range(0, 17, loop_unroll_factor=1, disallow_acc_multi_buffer=False, flatten=False):
            acc_copy_0_copy = acc
            acc_copy_0_copy_0 = acc_copy_0_copy
            # src[Gaussian_helion.py:25]: sy = tile_y + ry - halo_y
            v_0 = tl.cast(offset_2, tl.int32)
            v_1 = indices_0 + v_0
            v_2 = tl.full([], 8, tl.int32)
            v_3 = v_1 - v_2
            # src[Gaussian_helion.py:26]: sx = tile_x + rx - halo_x
            v_4 = tl.cast(offset_3, tl.int32)
            v_5 = indices_1 + v_4
            v_6 = tl.full([], 8, tl.int32)
            v_7 = v_5 - v_6
            # src[Gaussian_helion.py:29]: (sy[:, None] >= 0) & (sy[:, None] < H) &
            subscript = v_3[:, None]
            v_8 = tl.full([], 0, tl.int32)
            v_9 = subscript >= v_8
            subscript_1 = v_3[:, None]
            v_10 = tl.full([], 1024, tl.int32)
            v_11 = subscript_1 < v_10
            v_12 = v_9 & v_11
            # src[Gaussian_helion.py:30]: (sx[None, :] >= 0) & (sx[None, :] < W)
            subscript_2 = v_7[None, :]
            v_13 = tl.full([], 0, tl.int32)
            v_14 = subscript_2 >= v_13
            # src[Gaussian_helion.py:29]: (sy[:, None] >= 0) & (sy[:, None] < H) &
            # src[Gaussian_helion.py:30]: (sx[None, :] >= 0) & (sx[None, :] < W)
            v_15 = v_12 & v_14
            # src[Gaussian_helion.py:30]: (sx[None, :] >= 0) & (sx[None, :] < W)
            subscript_3 = v_7[None, :]
            v_16 = tl.full([], 1024, tl.int32)
            v_17 = subscript_3 < v_16
            # src[Gaussian_helion.py:29]: (sy[:, None] >= 0) & (sy[:, None] < H) &
            # src[Gaussian_helion.py:30]: (sx[None, :] >= 0) & (sx[None, :] < W)
            v_18 = v_15 & v_17
            # src[Gaussian_helion.py:33]: sy_c = sy.clamp(0, H - 1)
            v_19 = tl.full([], 0, tl.int32)
            v_20 = triton_helpers.maximum(v_3, v_19)
            v_21 = tl.full([], 1023, tl.int32)
            v_22 = triton_helpers.minimum(v_20, v_21)
            # src[Gaussian_helion.py:34]: sx_c = sx.clamp(0, W - 1)
            v_23 = tl.full([], 0, tl.int32)
            v_24 = triton_helpers.maximum(v_7, v_23)
            v_25 = tl.full([], 1023, tl.int32)
            v_26 = triton_helpers.minimum(v_24, v_25)
            # src[Gaussian_helion.py:36]: pix = torch.where(in_bounds, img[sy_c[:, None], sx_c[None, :]], torch.zeros_like(img[sy_c[:, None], sx_c[None, :]]))
            subscript_4 = v_22[:, None]
            subscript_5 = v_26[None, :]
            load = tl.load(img + (subscript_4 * 1024 + subscript_5 * 1), mask_1[None, :], other=0, eviction_policy='evict_last')
            full = tl.full([_BLOCK_SIZE_0, _BLOCK_SIZE_1], 0, tl.int32)
            v_27 = tl.where(v_18, load, full)
            # src[Gaussian_helion.py:38]: acc = acc + pix * filt[ry, rx]
            load_2 = tl.load(filt + (offset_2 * 17 + offset_3 * 1), None, eviction_policy='evict_first')
            v_28 = v_27 * load_2
            acc = acc_copy_0_copy_0 + v_28
    # src[Gaussian_helion.py:40]: out[tile_y, tile_x] = acc
    tl.store(tl.make_block_ptr(out, [1024, 1024], [1024, 1], [offset_0, offset_1], [_BLOCK_SIZE_0, _BLOCK_SIZE_1], [1, 0]), acc, boundary_check=[0, 1])

def conv2d_kernel(img: torch.Tensor, filt: torch.Tensor, out: torch.Tensor, *, _launcher=_default_launcher):
    # src[Gaussian_helion.py:14]: H, W = img.size()
    H, W = img.size()
    # src[Gaussian_helion.py:15]: R, S = filt.size()
    R, S = filt.size()
    # src[Gaussian_helion.py:20]: for tile_y, tile_x in hl.tile([H, W]):
    _BLOCK_SIZE_0 = 2
    _BLOCK_SIZE_1 = 2048
    # src[Gaussian_helion.py:20]: for tile_y, tile_x in hl.tile([H, W]):
    # src[Gaussian_helion.py:21]:     acc = hl.zeros([tile_y, tile_x], dtype=torch.int32)
    # src[Gaussian_helion.py:20-40]: ...
    _launcher(_helion_conv2d_kernel, (triton.cdiv(1024, _BLOCK_SIZE_0) * triton.cdiv(1024, _BLOCK_SIZE_1),), img, filt, out, _BLOCK_SIZE_0, _BLOCK_SIZE_1, num_warps=32, num_stages=2)
    # src[Gaussian_helion.py:42]: return out
    return out

def call():
    from torch._dynamo.testing import rand_strided
    # src[Gaussian_helion.py:9]: def conv2d_kernel(
    # src[Gaussian_helion.py:10]:     img:  torch.Tensor,
    # src[Gaussian_helion.py:11]:     filt: torch.Tensor,
    # src[Gaussian_helion.py:9-42]: ...
    img = rand_strided(size=(1024, 1024), stride=(1024, 1), dtype=torch.int32, device='cuda:0')
    filt = rand_strided(size=(17, 17), stride=(17, 1), dtype=torch.int32, device='cuda:0')
    out = rand_strided(size=(1024, 1024), stride=(1024, 1), dtype=torch.int32, device='cuda:0')
    conv2d_kernel(img, filt, out)
if __name__ == '__main__':
    call()
