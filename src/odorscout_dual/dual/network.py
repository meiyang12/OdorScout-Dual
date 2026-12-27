import torch
from torch import nn
class Net(nn.Module):
 def __init__(self,d,e):
  super().__init__()
  def branch(n):
   return nn.Sequential(nn.Dropout(.2),nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU())
  self.a=branch(d)
  self.b=branch(e)
  self.c=nn.Sequential(nn.Linear(192,64),nn.SiLU(),nn.Dropout(.3),nn.Linear(64,1))
 def forward(self,u,v):
  a,b=self.a(u),self.b(v)
  return self.c(torch.cat([a,b,a*b],1)).flatten()


