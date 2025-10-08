import torch
class LayerFault:

    def __init__(self,
                 injection : int,
                 layer_name: str,
                 layer_values: torch.Tensor):
        self.injection = injection
        self.layer_name = layer_name
        self.layer_values = layer_values
        
    def _print(self):
        print(f'Fault on layer {self.layer_name} tensor {self.layer_values}')

    def _to_string(self):
        return f'Fault on layer {self.layer_name}\ntensor {self.layer_values}'