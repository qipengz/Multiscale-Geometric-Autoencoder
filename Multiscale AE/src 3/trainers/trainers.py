import torch
import torch.nn as nn
import utils.regularizations
from torch.utils.data import DataLoader, Dataset
from utils.datasets import CustomDataset
import torch.func as func
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.functionals import get_laplacian, get_JGinvJT, relaxed_distortion_measure_JGinvJT


class BasicTrainer(nn.Module):
    def __init__(self, device='cpu'):
        super(BasicTrainer, self).__init__()
        self.device = device
        self.train_loader = None
        self.test_loader = None

    def get_dataloader(self, X_train, y_train, X_test, y_test, batch_size, device='cpu'):
        self.train_loader = DataLoader(
            dataset=CustomDataset(X_train,y_train,device),
            batch_size=batch_size,
            shuffle=True,
            drop_last=True
        )
        self.test_loader = DataLoader(
            dataset=CustomDataset(X_test,y_test,device),
            batch_size=batch_size,
            shuffle=False
        )
    
    def train(self, model, lr, epochs, step_size=3, gamma=0.5):
        self.lr = lr
        self.optim = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=1e-5)
        #self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optim, factor=0.1, patience=1000)
        #self.scheduler = torch.optim.lr_scheduler.StepLR(self.optim, step_size=10000, gamma=0.99)   
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(self.optim, milestones=[10000,4000], gamma=0.1)
        self.training_loop(model, epochs)

    def training_loop(self, model, epochs):
        pass

class AutoencoderTrainer(BasicTrainer):
    def __init__(self):
        super(AutoencoderTrainer, self).__init__()

    def training_loop(self, model, epochs):
        criterion = nn.MSELoss()
        for epoch in range(epochs): 
            for x, _, _ in self.train_loader:
                model.train()
                model.zero_grad()

                x_hat = model(x)

                train_total_loss = criterion(x_hat, x)
                train_total_loss.backward()
                self.optim.step()
            self.scheduler.step()
            
            model.eval()
            for x, _, _ in self.test_loader:
                x_hat = model(x)
                test_recon_loss = criterion(x_hat, x)

            print("Epoch: [{}/{}], \tTrain Loss: {:.6f}\n"\
                  "\t\tTest Reconstruction Loss: {:.6f}\n".format(
                epoch + 1,
                epochs,
                train_total_loss.data.item(),
                test_recon_loss.data.item()
            ))

# trainers/ggae_trainer.py


class GGAETrainer(BasicTrainer):
    def __init__(
        self, 
        lam=1e-2, 
        bandwidth=0.2, 
        distfunc_name='Euclidean_knn',
        k=5,
        limit=1e4,
        global_dist=None
    ):
        """
        GGAE trainer that adds geometry-based regularization (iso-loss).
        
        Args:
            lam (float): Weight for the iso-loss term.
            bandwidth (float): Kernel bandwidth for Laplacian.
            distfunc_name (str): 'Euclidean' or 'Euclidean_knn'.
            k (int): Number of neighbors for KNN if distfunc_name='Euclidean_knn'.
            limit (float): Dijkstra path limit for KNN distances.
            global_dist (torch.Tensor): Precomputed global distance matrix of shape (N, N).
        """
        super(GGAETrainer, self).__init__()
        self.lam = lam
        self.bandwidth = bandwidth
        self.distfunc_name = distfunc_name
        self.k = k
        self.limit = limit
        # We store the global distance matrix if available
        self.global_dist = global_dist

    def train(self, model, lr, epochs):
        """
        Setup the optimizer, then run the training loop.
        """
        self.lr = lr
        self.optim_enc = torch.optim.Adam(model.encoder.parameters(), lr=self.lr, weight_decay=1e-5)
        self.optim_dec = torch.optim.Adam(model.decoder.parameters(), lr=self.lr, weight_decay=1e-5)

        # Example: Use a scheduler on both
        self.scheduler_enc = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optim_enc, factor=0.9, patience=10
        )
        self.scheduler_dec = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optim_dec, factor=0.9, patience=10
        )

        self.training_loop(model, epochs)

    def training_loop(self, model, epochs):
        criterion = nn.MSELoss()

        for epoch in range(epochs):
            model.train()
            total_loss_val = 0.0
            for x, _, idx in self.train_loader:
                self.optim_enc.zero_grad()
                self.optim_dec.zero_grad()

                # Forward pass
                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)
                recon_loss = criterion(x_hat, x)

                # shape => (1, B, d) for X, (1, B, latent_dim) for Z
                X_ = x.unsqueeze(0)
                Z_ = z_hat.unsqueeze(0)

                # If we have a global distance matrix, slice it
                sub_dist = None
                if self.global_dist is not None:
                    # (N, N) -> slice with idx => shape (B, B)
                    sub_dist = self.global_dist[idx, :][:, idx]

                # Build the Laplacian
                L = get_laplacian(
                    X_,
                    distfunc_name=self.distfunc_name,
                    bandwidth=self.bandwidth,
                    precomputed_dist=sub_dist,
                    k=self.k,
                    limit=self.limit
                )

                # Compute the iso-loss
                H_tilde = get_JGinvJT(L, Z_)
                iso_loss = relaxed_distortion_measure_JGinvJT(H_tilde)

                # Combine the losses
                train_total_loss = recon_loss + self.lam * iso_loss
                train_total_loss.backward()
                self.optim_enc.step()
                self.optim_dec.step()

                total_loss_val += train_total_loss.item()

            avg_train_loss = total_loss_val / len(self.train_loader)

            # Step the schedulers using the average train loss
            self.scheduler_enc.step(avg_train_loss)
            self.scheduler_dec.step(avg_train_loss)

            # Evaluate on test set (optional)
            model.eval()
            test_recon_loss_val = 0.0
            with torch.no_grad():
                for x_test, _, _ in self.test_loader:
                    z_test = model.encoder(x_test)
                    x_test_hat = model.decoder(z_test)
                    test_recon_loss_val += criterion(x_test_hat, x_test).item()
            test_recon_loss_val /= len(self.test_loader)

            print(
                f"Epoch: [{epoch+1}/{epochs}], "
                f"Train Loss: {avg_train_loss:.6f}, "
                f"Iso Loss: {iso_loss.item():.6f}, "
                f"Test Recon Loss: {test_recon_loss_val:.6f}"
            )

class GeodesicAutoencoderTrainer(BasicTrainer):
    def __init__(self, regularization, GeoD, lam=1, device='cpu'):  
        super(GeodesicAutoencoderTrainer, self).__init__()
        self.GeoD = torch.tensor(GeoD, device=device, dtype=torch.float) # geodesic distance matrix
        self.lam = lam # regularization coefficient
        if regularization == 'GeoLoss':
            self.reg = utils.regularizations.GeoLoss(GeoD)
        elif regularization == 'LipLoss':
            self.reg = utils.regularizations.LipLoss(GeoD)
        elif regularization == 'RevLipLoss':
            self.reg = utils.regularizations.RevLipLoss(GeoD)
        elif regularization == 'SPAELoss':
            self.reg = utils.regularizations.SPAELoss(GeoD)
        elif regularization == 'AdaLipLoss':
            self.reg = utils.regularizations.AdaLipLoss(GeoD)
        elif regularization == 'LogLipLoss':
            self.reg = utils.regularizations.LogLipLoss(GeoD)
        else:
            raise ValueError("Invalid regularization type")

    def training_loop(self, model, epochs):
        criterion = nn.MSELoss()
        criterion.to(self.device)
        for epoch in range(epochs): 
            for x, _, ids in self.train_loader:
                model.train()
                model.zero_grad()

                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)

                self.reg.change_D(self.GeoD[ids,:][:,ids])
                regularization_loss = self.reg(z_hat)
                train_total_loss = criterion(x_hat, x) + self.lam * regularization_loss
                train_total_loss.backward()
                self.optim.step()
            self.scheduler.step()

            model.encoder.eval()
            model.decoder.eval()
            for x, _, ids in self.test_loader:
                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)
                test_recon_loss = criterion(x_hat, x)

            print("Epoch: [{}/{}], \tTrain Loss: {:.6f}\t Regularization: {:.6f}\n"\
                  "\t\tTest Reconstruction Loss: {:.6f}\n".format(
                epoch + 1,
                epochs,
                train_total_loss.data.item(),
                regularization_loss.data.item(),
                test_recon_loss.data.item()
            ))
            current_lr = self.optim.param_groups[0]['lr']
            print(f'Epoch {epoch}, Current LR: {current_lr}')

class GradientAutoencoderTrainer(BasicTrainer):
    def __init__(self, GeoD, reg_grad, reg_geo='AdaLipLoss', lam_grad=1, lam_geo=1, L=1, nbrs=None):
        super(GradientAutoencoderTrainer, self).__init__()
        self.GeoD = GeoD
        self.lam_grad = lam_grad
        self.lam_geo = lam_geo
        self.reg_grad = reg_grad
        self.reg_geo = reg_geo
        self.L = L
        self.nbrs = nbrs

        if reg_geo == 'GeoLoss':
            self.reg_geo = utils.regularizations.GeoLoss(GeoD)
        elif reg_geo == 'LipLoss':
            self.reg_geo = utils.regularizations.LipLoss(GeoD)
        elif reg_geo == 'SPAELoss':
            self.reg_geo = utils.regularizations.SPAELoss(GeoD)
        elif reg_geo == 'AdaLipLoss':
            self.reg_geo = utils.regularizations.AdaLipLoss(GeoD)
        elif reg_geo == 'LogLipLoss':
            self.reg_geo = utils.regularizations.LogLipLoss(GeoD)
        else:
            raise ValueError("Invalid regularization type")
    
    def training_loop(self, model, epochs):
        criterion = nn.MSELoss()
        for epoch in range(epochs):
            for x, _, ids in self.train_loader:
                model.train()
                model.zero_grad()

                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)
                #randomly select mini batch from z_hat
                batch_size = z_hat.size(0)
                indices = torch.randperm(batch_size)[:round(batch_size*1)]
                z_selected = z_hat[indices]
                #reconstruction loss & geodesic loss
                recon_loss = criterion(x_hat, x)
                self.reg_geo.change_D(self.GeoD[ids,:][:,ids])
                geo_loss = self.reg_geo(z_hat)

                if self.reg_grad == 'isometric':
                    jac_dec = func.vmap(func.jacfwd(model.decoder))(z_selected)
                    jac_dec = jac_dec.view(jac_dec.size(0), -1, jac_dec.size(-1))    
                    riem_metric_dec = torch.bmm(jac_dec.transpose(1,2),jac_dec)
                    grad_loss = torch.mean(torch.norm(riem_metric_dec - torch.eye(z_hat.shape[1]).repeat(z_selected.size(0),1,1), p='fro', dim=(1,2))**2)
                    train_total_loss = recon_loss + self.lam_grad * grad_loss + self.lam_geo * geo_loss
                elif self.reg_grad == 'tangent':
                    tangent_space = self.nbrs[ids]
                    jac_enc = func.vmap(func.jacfwd(model.encoder))(x[indices])
                    jac_enc = jac_enc.view(jac_enc.size(0), -1, jac_enc.size(-1))
                    riem_metric_enc = torch.bmm(jac_enc.transpose(1,2),jac_enc)
                    metric_diff = riem_metric_enc - torch.eye(x.shape[1]).repeat(x.size(0),1,1)
                    #metric_diff multiply tangent space from right
                    jac_enc = torch.bmm(metric_diff, tangent_space)
                    grad_loss = torch.mean(torch.norm(jac_enc, p='fro', dim=(1,2))**2)
                    train_total_loss = recon_loss + self.lam_grad * grad_loss + self.lam_geo * geo_loss


                elif self.reg_grad == 'contractive':
                    jac_enc = func.vmap(func.jacfwd(model.encoder))(x[indices])
                    jac_enc = jac_enc.view(jac_enc.size(0), -1, jac_enc.size(-1))
                    grad_loss = torch.mean(torch.norm(jac_enc, p='fro', dim=(1,2))**2)
                    train_total_loss = recon_loss + self.lam_grad * grad_loss + self.lam_geo * geo_loss
                elif self.reg_grad == 'bi-lipschitz':
                    jac_dec = func.vmap(func.jacfwd(model.decoder))(z_selected)
                    jac_dec = jac_dec.view(jac_dec.size(0), -1, jac_dec.size(-1))    
                    riem_metric_dec = torch.bmm(jac_dec.transpose(1,2),jac_dec)

                    diag = torch.diagonal(riem_metric_dec, dim1=1, dim2=2)
                    mask = ~torch.eye(z_hat.shape[1], dtype=bool, device=riem_metric_dec.device) # [dim, dim]
                    non_diag = riem_metric_dec[:,mask].view(riem_metric_dec.size(0), -1)
                    
                    non_diag_loss = torch.mean(torch.norm(non_diag, p=2, dim=1)**2)
                    #log maybe better?
                    diag_loss = torch.mean( torch.norm(F.relu(diag-self.L)+F.relu(1/self.L-diag), dim=1)**2)
                    grad_loss = non_diag_loss + diag_loss
                    train_total_loss = recon_loss + self.lam_grad * grad_loss + self.lam_geo * geo_loss
                elif self.reg_grad == 'bi-lipschitz_enc+dec':
                    jac_dec = func.vmap(func.jacfwd(model.decoder))(z_selected)
                    jac_dec = jac_dec.view(jac_dec.size(0), -1, jac_dec.size(-1))    
                    jac_enc = func.vmap(func.jacfwd(model.encoder))(x[indices])
                    jac_enc = jac_enc.view(jac_enc.size(0), -1, jac_enc.size(-1))

                    norm_enc = torch.mean(F.relu(torch.linalg.matrix_norm(jac_enc, ord=2)-torch.ones(z_selected.shape[0])*self.L)**2)
                    norm_dec = torch.mean(F.relu(torch.linalg.matrix_norm(jac_dec, ord=2)-torch.ones(z_selected.shape[0])*self.L)**2)
                    grad_loss = norm_enc + norm_dec
                    train_total_loss = recon_loss + self.lam_grad * grad_loss + self.lam_geo * geo_loss
                elif self.reg_grad == 'bi-lipschitz_dec':
                    jac_dec = func.vmap(func.jacfwd(model.decoder))(z_selected)
                    jac_dec = jac_dec.view(jac_dec.size(0), -1, jac_dec.size(-1))    
                    norm_up =  torch.mean(F.relu(torch.linalg.matrix_norm(jac_dec, ord=2)-torch.ones(z_selected.shape[0])*self.L)**2)
                    norm_low = torch.mean(F.relu(torch.ones(z_selected.shape[0])/self.L-torch.linalg.matrix_norm(jac_dec, ord=-2))**2)
                    grad_loss = norm_up + norm_low
                    train_total_loss = recon_loss + self.lam_grad * grad_loss + self.lam_geo * geo_loss
                elif self.reg_grad == 'bi-lipschitz_enc':
                    jac_enc = func.vmap(func.jacfwd(model.encoder))(x[indices])
                    jac_enc = jac_enc.view(jac_enc.size(0), -1, jac_enc.size(-1))
                    norm_up =  torch.mean(F.relu(torch.linalg.matrix_norm(jac_enc, ord=2)-torch.ones(z_selected.shape[0])*self.L)**2)
                    norm_low = torch.mean(F.relu(torch.ones(z_selected.shape[0])/self.L-torch.linalg.matrix_norm(jac_enc, ord=-2))**2)
                    grad_loss = norm_up + norm_low
                    train_total_loss = recon_loss + self.lam_grad * grad_loss + self.lam_geo * geo_loss
                elif self.reg_grad == 'geometric':
                    jac_dec = func.vmap(func.jacfwd(model.decoder))(z_selected)
                    jac_dec = jac_dec.view(jac_dec.size(0), -1, jac_dec.size(-1))    
                    riem_metric_dec = torch.bmm(jac_dec.transpose(1,2),jac_dec)
                    # calculate the logarithm of the generalized jacobian determinant
                    log_dets = torch.logdet(riem_metric_dec)
                    # replace nan values with a small number
                    eps = 1e-9
                    torch.nan_to_num(log_dets, nan=eps, posinf=eps, neginf=eps)
                    # calculate the variance of the logarithm of the generalized jacobian determinant
                    grad_loss = torch.var(log_dets)
                    train_total_loss = recon_loss + self.lam_grad * grad_loss + self.lam_geo * geo_loss
                else:
                    raise ValueError("Invalid regularization type")
                
                train_total_loss.backward()
                self.optim.step()
            self.scheduler.step()

            model.eval()
            for x, _, ids in self.test_loader:
                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)
                test_recon_loss = criterion(x_hat, x)
            
            print("Epoch: [{}/{}], \tTrain Loss: {:.6f}\t geo loss: {:.6f}\t grad loss: {:.6f}\n"\
                  "\t\tTest Reconstruction Loss: {:.6f}\n".format(
                epoch + 1,
                epochs,
                train_total_loss.data.item(),
                geo_loss.data.item(),
                grad_loss.data.item(),
                test_recon_loss.data.item()
            ))
            current_lr = self.optim.param_groups[0]['lr']
            print(f'Epoch {epoch}, Current LR: {current_lr}')


class MultiscaleAutoencoderTrainer(BasicTrainer):
    def __init__(self, regularization, GeoD, mode='isometric', lam_local=1, lam_global=1, lam_diag=1, alpha=[1.0, 2.0, 5.0], decay=0):
        super(MultiscaleAutoencoderTrainer, self).__init__()
        """
        mode: str ['isometric', 'conformal']
        If 'isometric', the model is trained with predetermined latent dim and using local isometric loss.
        If 'conformal', the model is trained with predetermined latent dim and using local conformal loss.
        If 'anisotropic', the model is trained with undetermined latent dim and using local anisotropic loss.

        alpha: 
        If 'isometric', alpha is not used.
        If 'conformal', alpha is not used.
        If 'anisotropic', alpha must be a list[latent_dim].
        """
        self.GeoD = GeoD # geodesic distance matrix
        self.lam_local = lam_local # regularization coefficient for local loss
        self.lam_global = lam_global # regularization coefficient for global loss
        self.lam_diag = lam_diag # regularization coefficient for diagonal loss
        self.alpha = torch.tensor(alpha).unsqueeze(0)
        self.decay = torch.tensor(decay)
        self.mode = mode
        if regularization == 'GeoLoss':
            self.reg_global = utils.regularizations.GeoLoss(GeoD)
        elif regularization == 'LipLoss':
            self.reg_global = utils.regularizations.LipLoss(GeoD)
        elif regularization == 'SPAELoss':
            self.reg_global = utils.regularizations.SPAELoss(GeoD)
        elif regularization == 'AdaLipLoss':
            self.reg_global = utils.regularizations.AdaLipLoss(GeoD)
        elif regularization == 'LogLipLoss':
            self.reg_global = utils.regularizations.LogLipLoss(GeoD)
        else:
            raise ValueError("Invalid regularization type")

    def training_loop(self, model, epochs):
        criterion = nn.MSELoss()
        for epoch in range(epochs): 
            for x, _, ids in self.train_loader:
                model.train()
                model.zero_grad()

                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)

                #randomly select mini batch from z_hat
                batch_size = z_hat.size(0)
                indices = torch.randperm(batch_size)[:round(batch_size*0.3)]
                z_selected = z_hat[indices]

                #reconstruction loss
                recon_loss = criterion(x_hat, x)
                #global loss
            
                self.reg_global.change_D(self.GeoD[ids,:][:,ids])
                global_loss = self.reg_global(z_hat)

                #warm up to avoid local minima
                if epoch < 0:
                    iso_dec_loss = torch.tensor([0.0])
                    iso_enc_loss = torch.tensor([0.0])
                    diag_loss = torch.tensor([0.0])
                    train_total_loss = recon_loss + torch.exp( - self.decay * epoch) * self.lam_global * global_loss
                elif self.mode == 'isometric_test':
                    #先截取submatrix再乘可以减少计算量
                    jac_enc = func.vmap(func.jacfwd(model.encoder))(x[indices])
                    jac_enc = jac_enc.view(jac_enc.size(0), -1, jac_enc.size(-1))
                    riem_metric_enc = torch.bmm(jac_enc.transpose(1,2),jac_enc)
                    #提取2x2的子矩阵
                    #riem_metric_enc = riem_metric_enc[:,:2,:2]
                    diag = torch.tensor([1]*z_hat.shape[1]+[0]*(x.shape[1]-z_hat.shape[1]))
                    eye = torch.diag(diag)
                    iso_enc_loss = torch.mean(torch.norm(riem_metric_enc - eye.repeat(z_selected.size(0),1,1), p='fro', dim=(1,2))**2)
                    #print('iso_enc_loss:',iso_enc_loss)
                    train_total_loss = recon_loss + self.lam_local * iso_enc_loss + torch.exp( - self.decay * epoch) * self.lam_global * global_loss
                    diag_loss = torch.tensor([0.0])
                    iso_loss = iso_enc_loss
                else:
                    #compute local loss
                    jac_dec = func.vmap(func.jacfwd(model.decoder))(z_selected)
                    jac_dec = jac_dec.view(jac_dec.size(0), -1, jac_dec.size(-1))    
                    riem_metric_dec = torch.bmm(jac_dec.transpose(1,2),jac_dec)
                    if self.mode == 'isometric':
                        iso_dec_loss = torch.mean(torch.norm(riem_metric_dec - torch.eye(z_hat.shape[1]).repeat(z_selected.size(0),1,1), p='fro', dim=(1,2))**2)
                        train_total_loss = recon_loss + self.lam_local * iso_dec_loss + torch.exp( - self.decay * epoch) * self.lam_global * global_loss
                        diag_loss = torch.tensor([0.0])
                        iso_loss = iso_dec_loss
                    elif self.mode == 'conformal':
                        diag = torch.diagonal(riem_metric_dec, dim1=1, dim2=2)
                        mask = ~torch.eye(z_hat.shape[1], dtype=bool, device=riem_metric_dec.device)
                        non_diag = riem_metric_dec[:,mask].view(riem_metric_dec.size(0), -1)
                        iso_dec_loss = torch.mean(torch.norm(non_diag, p=2, dim=1)**2)
                        diag_loss = torch.mean( torch.var(diag,dim=1))
                        iso_loss = iso_dec_loss
                        train_total_loss = recon_loss + self.lam_local * iso_dec_loss + torch.exp( - self.decay * epoch) * self.lam_global * global_loss + self.lam_diag * diag_loss
                    elif self.mode == 'anisotropic':
                        diag = torch.diagonal(riem_metric_dec, dim1=1, dim2=2)
                        mask = ~torch.eye(z_hat.shape[1], dtype=bool, device=riem_metric_dec.device) # [dim, dim]
                        non_diag = riem_metric_dec[:,mask].view(riem_metric_dec.size(0), -1)
                        iso_dec_loss = torch.mean(torch.norm(non_diag, p=2, dim=1)**2)
                        #self.alpha = torch.tensor([1.0, 2.0, 5.0]).unsqueeze(0)
                        #each row of diag multiply by alpha
                        diag_loss = torch.mean( torch.sum((torch.abs(diag)) * self.alpha, dim=1)**2 )
                        train_total_loss = recon_loss + self.lam_local * iso_dec_loss + torch.exp( -self.decay * epoch) * self.lam_global * global_loss + self.lam_diag * diag_loss

                train_total_loss.backward()
                self.optim.step()
            self.scheduler.step()

            model.eval()
            for x, _, ids in self.test_loader:
                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)
                test_recon_loss = criterion(x_hat, x)

            print("Epoch: [{}/{}], \tTrain Reconstruction Loss: {:.6f}\t global loss: {:.6f}\t local loss: {:.6f}\t diag loss: {:.6f}\n"\
                  "\t\tTest Reconstruction Loss: {:.6f}\n".format(
                epoch + 1,
                epochs,
                train_total_loss.data.item(),
                global_loss.data.item(),
                iso_loss.data.item(),
                diag_loss.data.item(),
                test_recon_loss.data.item()
            ))
            current_lr = self.optim.param_groups[0]['lr']
            print(f'Epoch {epoch}, Current LR: {current_lr}')


class GeometricAutoencoderTrainer(BasicTrainer):
    def __init__(self, GeoD, lam_local=1, lam_global=1):
        super(GeometricAutoencoderTrainer, self).__init__()
        self.lam_local = lam_local # regularization coefficient
        self.lam_global = lam_global # regularization coefficient
        self.GeoD = GeoD # geodesic distance matrix
        self.reg_global = utils.regularizations.LogLipLoss(GeoD)

    def training_loop(self, model, epochs):
        criterion = nn.MSELoss()
        for epoch in range(epochs): 
            for x, _, ids in self.train_loader:
                model.train()
                model.zero_grad()

                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)

                #randomly select mini batch from z_hat
                batch_size = z_hat.size(0)
                indices = torch.randperm(batch_size)[:round(batch_size*1)]
                z_selected = z_hat[indices]

                #reconstruction loss
                recon_loss = criterion(x_hat, x)

                self.reg_global.change_D(self.GeoD[ids,:][:,ids])
                global_loss = self.reg_global(z_hat)
                #Area loss
                #jac_dec = utils.functionals.compute_jacobian(model.decoder, z_selected)
                jac_dec = func.vmap(func.jacfwd(model.decoder))(z_selected)
                jac_dec = jac_dec.view(jac_dec.size(0), -1, jac_dec.size(-1)) 
                riem_metric_dec = torch.bmm(jac_dec.transpose(1,2),jac_dec)
                # calculate the logarithm of the generalized jacobian determinant
                log_dets = torch.logdet(riem_metric_dec)

                # replace nan values with a small number
                eps = 1e-9
                torch.nan_to_num(log_dets, nan=eps, posinf=eps, neginf=eps)
                # calculate the variance of the logarithm of the generalized jacobian determinant
                area_loss = torch.var(log_dets)
                
                train_total_loss = recon_loss + self.lam_local * area_loss + self.lam_global * global_loss
                train_total_loss.backward()
                self.optim.step()
            self.scheduler.step()

            model.eval()
            for x, _, ids in self.test_loader:
                z_hat = model.encoder(x)
                x_hat = model.decoder(z_hat)
                test_recon_loss = criterion(x_hat, x)

            print("Epoch: [{}/{}], \tTrain Loss: {:.6f}\t Regularization: {:.6f}\n"\
                  "\t\tTest Reconstruction Loss: {:.6f}\n".format(
                epoch + 1,
                epochs,
                train_total_loss.data.item(),
                area_loss.data.item(),
                test_recon_loss.data.item()
            ))
            
class GRAETrainer(BasicTrainer):
    def __init__(self, target_embedding, lam=1):
        super(GRAETrainer, self).__init__()
        self.lam = lam
        self.target_embedding = target_embedding

    def training_loop(self, model, epochs):
        criterion = nn.MSELoss()
        for epoch in range(epochs):
            for x, _, idx in self.train_loader:
                model.train()
                model.zero_grad()
                
                z = model.encoder(x)
                x_hat = model(x)
                train_total_loss = criterion(x_hat, x) + self.lam * criterion(z, self.target_embedding[idx])
                train_total_loss.backward()
                self.optim.step()
            self.scheduler.step(train_total_loss)

            model.eval()
            for x, _, _ in self.test_loader:
                x_hat = model(x)
                test_recon_loss = criterion(x_hat, x)

            print("Epoch: [{}/{}], \tTrain Loss: {:.6f}\n"\
                  "\t\tTest Reconstruction Loss: {:.6f}\n".format(
                epoch + 1,
                epochs,
                train_total_loss.data.item(),
                test_recon_loss.data.item()
            ))