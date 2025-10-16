import torch
from torch import nn
import numpy as np
import torch.nn.functional as F


class GeodesicBasedLoss(nn.Module):
    def __init__(self, D=None):
        super(GeodesicBasedLoss, self).__init__()
        # D is the distance matrix
        self.D = D
        self.D = torch.from_numpy(self.D).float()
        self.D.requires_grad = False
    
    def change_D(self, D):
        self.D = D
        if not isinstance(self.D, torch.Tensor):
            self.D = torch.from_numpy(self.D).float()
        self.D.requires_grad = False
    
    def _get_latent_distance(self, z):
        # compute the pairwise distance matrix for latent vectors
        z = z.view(z.size(0), -1)
        z_expanded = z.unsqueeze(1)
        z_t = z.unsqueeze(0)
        p = z_expanded - z_t
        p = torch.norm(p, p=2, dim=2)
        return p
    
    def forward(self, x):
        pass

#Geodesic loss
class GeoLoss(GeodesicBasedLoss):
    def __init__(self, D):
        super(GeoLoss, self).__init__(D)

    def forward(self, z):
        p = self._get_latent_distance(z)
        loss = torch.mean((p - self.D) ** 2)
        return loss

#Lipschitz loss
class LipLoss(GeodesicBasedLoss):
    def __init__(self, D):
        super(LipLoss, self).__init__(D)
        
    def forward(self, z):
        D = self.D.clone()
        D.fill_diagonal_(1)
        p = self._get_latent_distance(z)
        
        lip = p / D
        lip.fill_diagonal_(1)

        mask = torch.ones_like(lip) - torch.eye(lip.size(0), device=lip.device)
        loss = torch.sum((lip - 1) ** 2 * mask) / (D.size(0) * (D.size(0) - 1))
        return loss

class LogLipLoss(GeodesicBasedLoss):
    def __init__(self, D, epsilon=1e-12):
        super(LogLipLoss, self).__init__(D)
        self.epsilon = torch.tensor(epsilon)
    
    def forward(self, z):
        D = self.D.clone()
        D.fill_diagonal_(1)
        p = self._get_latent_distance(z)
        lip = p / D + torch.ones_like(p) * self.epsilon
    
        # remove the diagonal elements
        n = lip.size(0)
        mask = ~torch.eye(n, dtype=bool, device=lip.device)
        lip_no_diag = lip[mask].view(n, n-1)
        log_lip = torch.log(lip_no_diag)
        loss = torch.mean(log_lip ** 2)
        return loss


class AdaLipLoss(GeodesicBasedLoss):
    def __init__(self, D):
        super(AdaLipLoss, self).__init__(D)
        self.d_max = torch.max(self.D)
        self.d_min = torch.min(self.D)
    
    def forward(self, z):
        
        D = self.D.clone()
        p = self._get_latent_distance(z)
        mask_upper = torch.triu(torch.ones_like(D), diagonal=1).bool()
        mask = D > 0.2 * self.d_max
        #mask_upper = mask_upper & mask
        D = D[mask_upper]
        p = p[mask_upper]
        lip = p / D
        #
        #loss = torch.mean( ( (5*D/self.d_max+1) * F.relu(-torch.log(lip/0.8)) + (D/self.d_max+1)*F.relu(lip-1.0))**2)
        #可以的
        #loss = torch.mean( ( (D/self.d_max+1) * F.relu(-torch.log(lip/0.8)) + (D/self.d_max+1)*F.relu(lip-1.2+0.2*D/self.d_max))**2)
        #loss = torch.mean( ( (D/self.d_max+1) * F.relu(-torch.log(lip/0.8)) + (D/self.d_max+1)*F.relu(lip-1.0))**2)
        #可以的
        #loss = torch.mean( ( (D/self.d_max+1) * F.relu(-torch.log(lip/0.8)) + 3*F.relu(lip-1.0))**2)
        #可以的
        #loss =torch.mean(  F.relu(-torch.log(lip/ (0.6*(D/self.d_max)+0.2) )) + 3*F.relu(lip-1.0))
        loss = torch.mean(  5*F.relu(0.5-lip) + 1*F.relu(lip-1.0))
        return loss


#SPAE loss
class SPAELoss(GeodesicBasedLoss):
    def __init__(self, D, type = 'R1', epsilon = 1e-12):
        super(SPAELoss, self).__init__(D)
        self.type = type
        self.epsilon = torch.tensor(epsilon)
        
    def forward(self, z):
        D = self.D.clone()
        D.fill_diagonal_(1)
        p = self._get_latent_distance(z)
        lip = p / D + torch.ones_like(p) * self.epsilon
    
        # remove the diagonal elements
        n = lip.size(0)
        mask = ~torch.eye(n, dtype=bool, device=lip.device)
        lip_no_diag = lip[mask].view(n, n-1)
        log_lip = torch.log(lip_no_diag)
       
        
        if self.type == 'R1':
            #compute variance for each row
            Xi = torch.var(log_lip, dim=1)
            loss = torch.mean(Xi)
        elif self.type == 'R2':
            #compute variance for whole matrix
            loss = torch.var(log_lip)
        else:
            raise ValueError('Invalid type: %s' % self.type)
        
        return loss







        