import torch.nn as nn
import pywt
import matplotlib.pyplot as plt
import torch

class DWT(nn.Module):
    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False
        

    def forward(self, x):
        return dwt_init(x)
def dwt_init(x):
    corf = pywt.dwt2(x.detach().cpu().numpy(), 'haar')
    LL, (LH, HL,HH) = corf
    LL = torch.tensor(LL).cuda()
    LH = torch.tensor(LH).cuda()
    HL = torch.tensor(HL).cuda()
    HH = torch.tensor(HH).cuda()
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4
    x_hh =torch.cat((x_HL, x_LH, x_HH), dim=1)
    return x_LL, x_hh
    
    
    
    
    
    
    
    
    
    
    
    
    
import pywt
import math
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function
from torch.autograd import Variable, gradcheck
from .submodules import ConvLayer




class DWT_Function(Function):
    @staticmethod
    def forward(ctx, x, w_ll, w_lh, w_hl, w_hh):
        x = x.contiguous()
        ctx.save_for_backward(w_ll, w_lh, w_hl, w_hh)
        ctx.shape = x.shape

        dim = x.shape[1]
        x_ll = torch.nn.functional.conv2d(x, w_ll.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_lh = torch.nn.functional.conv2d(x, w_lh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hl = torch.nn.functional.conv2d(x, w_hl.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hh = torch.nn.functional.conv2d(x, w_hh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_HH = torch.cat([x_lh, x_hl, x_hh], dim=1)
        return x_ll, x_HH

    @staticmethod
    def backward(ctx, grad_x_ll, grad_x_HH):
        """
        Arguments:
        - grad_x_ll: Gradient of the loss with respect to x_ll (low-frequency component).
        - grad_x_HH: Gradient of the loss with respect to x_HH (concatenated high-frequency components).
        """
        w_ll, w_lh, w_hl, w_hh = ctx.saved_tensors
        B, C, H, W = ctx.shape

        # Gradient for low-frequency component
        grad_x_ll = torch.nn.functional.conv_transpose2d(
            grad_x_ll, w_ll.expand(C, -1, -1, -1), stride=2, groups=C
        )

        # Gradient for high-frequency components
        grad_x_HH_split = torch.split(grad_x_HH, C, dim=1)  # Split into three parts
        grad_x_lh = torch.nn.functional.conv_transpose2d(
            grad_x_HH_split[0], w_lh.expand(C, -1, -1, -1), stride=2, groups=C
        )
        grad_x_hl = torch.nn.functional.conv_transpose2d(
            grad_x_HH_split[1], w_hl.expand(C, -1, -1, -1), stride=2, groups=C
        )
        grad_x_hh = torch.nn.functional.conv_transpose2d(
            grad_x_HH_split[2], w_hh.expand(C, -1, -1, -1), stride=2, groups=C
        )

        # Combine gradients
        grad_x = grad_x_ll + grad_x_lh + grad_x_hl + grad_x_hh

        return grad_x, None, None, None, None


class IDWT_Function(Function):
    @staticmethod
    def forward(ctx, x, filters):
        ctx.save_for_backward(filters)
        ctx.shape = x.shape

        B, _, H, W = x.shape
        x = x.view(B, 4, -1, H, W).transpose(1, 2)
        C = x.shape[1]
        x = x.reshape(B, -1, H, W)
        filters = filters.repeat(C, 1, 1, 1)
        x = torch.nn.functional.conv_transpose2d(x, filters, stride=2, groups=C)
        return x

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            filters = ctx.saved_tensors
            filters = filters[0]
            B, C, H, W = ctx.shape
            C = C // 4
            dx = dx.contiguous()

            w_ll, w_lh, w_hl, w_hh = torch.unbind(filters, dim=0)
            x_ll = torch.nn.functional.conv2d(dx, w_ll.unsqueeze(1).expand(C, -1, -1, -1), stride=2, groups=C)
            x_lh = torch.nn.functional.conv2d(dx, w_lh.unsqueeze(1).expand(C, -1, -1, -1), stride=2, groups=C)
            x_hl = torch.nn.functional.conv2d(dx, w_hl.unsqueeze(1).expand(C, -1, -1, -1), stride=2, groups=C)
            x_hh = torch.nn.functional.conv2d(dx, w_hh.unsqueeze(1).expand(C, -1, -1, -1), stride=2, groups=C)
            dx = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)
        return dx, None


class IDWT_2D(nn.Module):
    def __init__(self, wave):
        super(IDWT_2D, self).__init__()
        w = pywt.Wavelet(wave)
        rec_hi = torch.Tensor(w.rec_hi)
        rec_lo = torch.Tensor(w.rec_lo)

        w_ll = rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1)
        w_lh = rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1)
        w_hl = rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1)
        w_hh = rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)

        w_ll = w_ll.unsqueeze(0).unsqueeze(1)
        w_lh = w_lh.unsqueeze(0).unsqueeze(1)
        w_hl = w_hl.unsqueeze(0).unsqueeze(1)
        w_hh = w_hh.unsqueeze(0).unsqueeze(1)
        filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0)
        self.register_buffer('filters', filters)
        #self.filters = self.filters.to(dtype=torch.float16)
        self.filters = self.filters.to(dtype=torch.float32)
    def forward(self, x):
        return IDWT_Function.apply(x, self.filters)


class DWT_2D(nn.Module):
    def __init__(self, wave):
        super(DWT_2D, self).__init__()
        w = pywt.Wavelet(wave)
        dec_hi = torch.Tensor(w.dec_hi[::-1])
        dec_lo = torch.Tensor(w.dec_lo[::-1])

        w_ll = dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1)
        w_lh = dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1)
        w_hl = dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1)
        w_hh = dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)

        self.register_buffer('w_ll', w_ll.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_lh', w_lh.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_hl', w_hl.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_hh', w_hh.unsqueeze(0).unsqueeze(0))

        #self.w_ll = self.w_ll.to(dtype=torch.float16)
        #self.w_lh = self.w_lh.to(dtype=torch.float16)
        #self.w_hl = self.w_hl.to(dtype=torch.float16)
        #self.w_hh = self.w_hh.to(dtype=torch.float16)

        self.w_ll = self.w_ll.to(dtype=torch.float32)
        self.w_lh = self.w_lh.to(dtype=torch.float32)
        self.w_hl = self.w_hl.to(dtype=torch.float32)
        self.w_hh = self.w_hh.to(dtype=torch.float32)

    def forward(self, x):
        return DWT_Function.apply(x, self.w_ll, self.w_lh, self.w_hl, self.w_hh)
