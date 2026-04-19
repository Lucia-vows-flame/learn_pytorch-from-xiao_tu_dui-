import torch
import torch.nn as nn

input = torch.tensor([[1, -0.5], [-1, 3]])
input = torch.reshape(input, (-1, 1, 2, 2))
print(input.shape)

class ReLu(nn.Module):
        def __init__(self):
                super(ReLu, self).__init__()
                self.relu = nn.ReLU()
        def forward(self, input):
                output = self.relu(input)
                return output

relu = ReLu()
output = relu(input)
print(output)