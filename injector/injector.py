import torch
import numpy as np
import copy
import triton
import triton.language as tl

class MultipleWeightFaultInjector:

    def __init__(self, network):

        self.network = network
        self.faults_per_layer = []
        # self.golden_values = []
        self.golden_net = copy.deepcopy(network)

    def __inject_faults(self, faults_per_layer, values = None):
        self.faults_per_layer = faults_per_layer
        
        # Bit-flip
        for fault in self.faults_per_layer:
            # print(self.network.state_dict()[fault.layer_name + ".weight"].original_weight_tensor.tensor_impl.data.get_plain()[0].shape)
            param = self.network.state_dict()[fault.layer_name + ".weight"]
            # print("PARAM",param)
            if hasattr(param, 'original_weight_tensor'):
                c_val = param.original_weight_tensor.tensor_impl.data.get_plain()[0]
                c_val =  c_val ^ fault.layer_values
                self.network.state_dict()[fault.layer_name + ".weight"].original_weight_tensor.tensor_impl.data.get_plain()[0][:] = c_val
            else:
                c_val = param
                # c_val =  c_val ^ fault.layer_values
                if param.is_cuda:
                    # print(dir(self.network.state_dict()[fault.layer_name + ".weight"]))
                    c_val = float_xor_cuda(c_val, fault.layer_values)
                    # print("VAL",c_val)
                else:
                    c_val =  c_val ^ fault.layer_values
                self.network.state_dict()[fault.layer_name + ".weight"].copy_(c_val)
            # print(self.network.state_dict()[fault.layer_name + ".weight"])
            
    def restore_golden(self):
        """
        Restore the value of the faulted network weight to its golden value
        """
        if self.faults_per_layer is None:
            print('CRITICAL ERROR: impossible to restore the golden value before setting a fault')
            quit()
        self.network.load_state_dict(copy.deepcopy(self.golden_net.state_dict()))

    def inject_bit_flips(self,
                        faults):
        """
        Inject a bit-flip in the specified layer at the tensor_index position for the specified bit
        :param layer_name: The name of the layer
        :param tensor_index: The index of the weight to fault inside the tensor
        :param bit: The bit where to inject the fault
        """
        self.__inject_faults(faults)

    def inject_stuck_at(self,
                        faults, values = None):
        """
        Inject a stuck-at fault to the specified value in the specified layer at the tensor_index position for the
        specified bit
        :param layer_name: The name of the layer
        :param tensor_index: The index of the weight to fault inside the tensor
        :param bit: The bit where to inject the fault
        :param value: The stuck-at value to set
        """
        self.__inject_faults(faults, values)

@triton.jit
def uint_xor_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    out = a ^ b
    tl.store(out_ptr + offsets, out, mask=mask)

def float_xor_cuda(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.shape == b.shape
    assert a.dtype == torch.float32 and b.dtype == torch.float32
    assert a.is_cuda and b.is_cuda

    a_u32 = a.view(torch.uint32)
    b_u32 = b.view(torch.uint32)
    out_u32 = torch.empty_like(a_u32)

    BLOCK_SIZE = 256
    grid = lambda META: (triton.cdiv(a.numel(), META['BLOCK_SIZE']),)

    uint_xor_kernel[grid](
        a_u32, b_u32, out_u32,
        n_elements=a.numel(),
        BLOCK_SIZE=BLOCK_SIZE
    )

    return out_u32.view(torch.float32)