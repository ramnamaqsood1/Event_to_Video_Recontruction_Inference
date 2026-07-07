import torch
import torch.nn as nn
import torch.nn.functional as f
from .submodules import ConvLayer, UpsampleConvLayer,UpsampleConvLayer1, RecurrentConvLayer, ResidualBlock
from .dwt import DWT_2D,IDWT_2D
class WaveE2VID(nn.Module):
    def __init__(self):
        super(WaveE2VID, self).__init__()
        self.dwt = DWT_2D(wave='haar')
        self.iwt = IDWT_2D(wave='haar')
        kernel_size = 5
        self.head = ConvLayer(5, 16, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')   # 128, 128, 16

        # FA-Encoders-1
        self.conv = ConvLayer(16, 16, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')  # 64, 64, 16
        self.conv1 = ConvLayer(48, 48, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')  # 64, 64, 48
        self.rec0 = RecurrentConvLayer(64, 64, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')  # 64, 64, 64

        # FA-Encoders-2
        self.conv2 = ConvLayer(64, 64, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')  # 64, 64, 16
        self.conv3 = ConvLayer(192, 192, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')  # 64, 64, 48
        self.rec1 = RecurrentConvLayer(256, 256, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')  # 64, 64, 64

        # Residual Layer
        self.res = ResidualBlock(256, 256)

        # FA-Decoders-1
        self.up1 = UpsampleConvLayer(256, 64, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')
        self.up2 = UpsampleConvLayer1(80, 16, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')

        # CONVLSTM
        self.rec2 = RecurrentConvLayer(16, 16, kernel_size, padding=kernel_size // 2, stride=1, activation='relu', norm='BN')
        self.pred = ConvLayer(16, 1, 1, padding=1 // 2, stride=1, activation=None, norm=None)

        # Recurrent states
        self.num_states = 3 # Number of recurrent layers
        self._states = [None] * self.num_states

    @property
    def states(self):
        """Getter for the states."""
        return self._states

    @states.setter
    def states(self, states):
        """Setter for the states."""
        self._states = states

    def reset_states(self):
        """Reset states to None."""
        self._states = [None] * self.num_states

    def forward(self, x_in, states):
        if states is None:
            states = [None] * 3                        
        head = self.head(x_in)   # 128, 128, 16      
        # First FA-Encoder
        F1_LL, F1_HH = self.dwt(head)  # 64, 64, 64
        conv1_LL = self.conv(F1_LL)
        conv1_HH = self.conv1(F1_HH)
        F1 = torch.cat((conv1_LL, conv1_HH), dim=1)    # 64, 64, 64        
        rec0, state0 = self.rec0(F1, states[0])      
        F1_iwt = self.iwt(rec0)
        # Second FA-Encoder
        F2_LL, F2_HH = self.dwt(rec0)  # 32, 32, 256
        conv2_LL = self.conv2(F2_LL)
        conv2_HH = self.conv3(F2_HH)
        F2 = torch.cat((conv2_LL, conv2_HH), dim=1)    # 32, 32, 256       
        rec1, state1 = self.rec1(F2, states[1])         
        F2_iwt = self.iwt(rec1)            
        # Residual Layer
        res = self.res(rec1)       
        # FA-Decoders-1
        x = res + rec1       
        up1 = self.up1(x, F2_iwt)
        up2 = self.up2(up1, F1_iwt)       
        rec2, state2 = self.rec2(up2,states[2])
        # Prediction Layer
        x = self.pred(rec2+head)         
        states = [state0, state1, state2]
        return x, states
        
def copy_states(states):
    """
    LSTM states: [(torch.tensor, torch.tensor), ...]
    GRU states: [torch.tensor, ...]
    """
    if states[0] is None:
        return copy.deepcopy(states)
    return recursive_clone(states)

        


