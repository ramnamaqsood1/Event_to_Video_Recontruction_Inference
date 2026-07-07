from .mysubmodules import ConvLayer,RecurrentConvLayer,UpsampleConvLayer,ResidualBlock
from .model_util import skip_concat, skip_sum
from .cross_attn import EventImage_ChannelAttentionTransformerBlock
import torch
import torch.nn as nn
from .image_moduleHF_visualization import WEF 
import os
import time
import torchvision.utils as vutils
import torch
import torch.nn.functional as F

def align_to(x, ref):
    _, _, H, W = ref.shape
    return x[:, :, :H, :W]	
import cv2
import numpy as np
import os
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            
class UNetmain(nn.Module):
     def __init__(self,  num_bins=5):
        super(UNetmain, self).__init__()
   
        self.recurrent_block_type = 'convlstm'  
        self.head = ConvLayer(5, 32, 3, 1, 1, norm=None)
        self.convRec1 = RecurrentConvLayer(32,64, kernel_size=3, stride=2, padding=1, recurrent_block_type=self.recurrent_block_type, norm=None)
        self.convRec2 = RecurrentConvLayer(64,128, kernel_size=3, stride=2, padding=1, recurrent_block_type=self.recurrent_block_type, norm=None)
        self.convRec3 = RecurrentConvLayer(128,256, kernel_size=3, stride=2, padding=1, recurrent_block_type=self.recurrent_block_type, norm=None)
        self.wef1 = WEF(in_ch=1, out_ch=64 )
        self.wef2 = WEF(in_ch=1, out_ch=128 )
        self.wef3 = WEF(in_ch=1, out_ch=256 )
        self.cdab1 = EventImage_ChannelAttentionTransformerBlock(dim=64,num_heads=2, ffn_expansion_factor=2)
        self.cdab2 = EventImage_ChannelAttentionTransformerBlock(dim=128,num_heads=4, ffn_expansion_factor=2)
        self.cdab3 = EventImage_ChannelAttentionTransformerBlock(dim=256,num_heads=8, ffn_expansion_factor=2)
        self.x_res = ResidualBlock(256,256, norm=None)
        self.up1 = UpsampleConvLayer(256,128, kernel_size=5, stride=1, padding=2, norm=None)
        self.up2 = UpsampleConvLayer(128,64, kernel_size=5, stride=1, padding=2, norm=None)
        self.up3 = UpsampleConvLayer(64,32, kernel_size=5, stride=1, padding=2, norm=None)
        self.pred = ConvLayer(in_channels=32, out_channels=1, kernel_size=1, stride=1, padding=0,norm=None,activation=None)
        self.skip = skip_sum
        self.skip1 = skip_concat
        self.num_states = 3
       
                
     def forward(self, ev, prev_rec, prev_states):
    
        if prev_states is None:
               prev_states = [None]*self.num_states
               
        head = ev #                128 x 128 x 5
        ev_head = self.head(head) # 128 x 128 x 32
        ev_rec1, state1 = self.convRec1(ev_head, prev_states[0])   
        # RECONSTRUCTED IMAGE FEATURE PATH
        x_rec1 , x_LL1,idwt = self.wef1(prev_rec)   # 64 x 64 x 32
        x_rec2 , x_LL2, idwt= self.wef2(x_LL1)      # 32 x 32 x 64
        x_rec3 , x_LL3, idwt = self.wef3(x_LL2)      # 16 x 16 x 128
       ## print("x_rec1", x_rec1.shape)
        #print("ev_rec1", ev_rec1.shape)
        fuse1 = self.cdab1(x_rec1,ev_rec1)
        ev_rec2, state2 = self.convRec2(fuse1, prev_states[1])   # 32 x 32 x 64
        fuse2 = self.cdab2(x_rec2,ev_rec2)
        ev_rec3, state3 = self.convRec3(fuse2, prev_states[2])   # 32 x 32 x 64
        
        fuse3 = self.cdab3(x_rec3,ev_rec3)
        
        #residual block
        x_res = self.x_res(fuse3)          
        # UPsampling blocks
        up1 = self.up1(self.skip(x_res, fuse3))
        up1 = align_to(up1, fuse2)
        up2 = self.up2(self.skip(up1, fuse2))
        up3 = self.up3(self.skip(up2, fuse1))
        img = self.pred(self.skip(up3, ev_head))
        stats = [state1, state2, state3]

              
        return img, stats
        




