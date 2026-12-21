import os
import sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage2_train_my_policy import PolicyRunner

def make_policy(env=None, **kwargs):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return PolicyRunner(torch.load(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pth"),
        map_location=device, 
        weights_only=False
    ), device=device)
