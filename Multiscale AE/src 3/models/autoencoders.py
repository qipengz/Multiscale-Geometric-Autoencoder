from . import coders
import torch.nn as nn
import torch

class Autoencoder(nn.Module):
    def __init__(self, input_size=3, hidden_layer_size=512, latent_size=2):
        super(Autoencoder, self).__init__()
        self.encoder = coders.Encoder(input_size=input_size, hidden_layer_size=hidden_layer_size, latent_size=latent_size)
        self.decoder = coders.Decoder(latent_size=latent_size, hidden_layer_size=hidden_layer_size, output_size=input_size)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon
    
    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(torch.load(path))

    def get_encoder_jacobian(self, x):
        jacobian = torch.autograd.functional.jacobian(self.encoder, x, create_graph=True)
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)
    
    def get_decoder_jacobian(self, z):
        jacobian = torch.autograd.functional.jacobian(self.decoder, z, create_graph=True)
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)
    
    def compute_reconstruction_loss(self, x):
        recon = self.forward(x)
        loss = nn.MSELoss()(recon, x)
        return loss

class DspritesAutoencoder(nn.Module):
    def __init__(self, in_chan=1, out_chan=3, nh=32):
        super(DspritesAutoencoder, self).__init__()
        self.encoder = coders.ConvNet64(in_chan=in_chan, out_chan=out_chan, nh=nh,  out_activation="linear", activation="relu")
        self.decoder = coders.DeConvNet64(in_chan=out_chan, out_chan=in_chan, nh=nh, out_activation="linear", activation="relu")

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon
    
    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(torch.load(path))

    def get_encoder_jacobian(self, x):
        jacobian = torch.autograd.functional.jacobian(self.encoder, x, create_graph=True)
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)
    
    def get_decoder_jacobian(self, z):
        jacobian = torch.autograd.functional.jacobian(self.decoder, z, create_graph=True)
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)

from . import coders
import torch
import torch.nn as nn

class TeapotAutoencoder(nn.Module):
    """
    An autoencoder that uses ConvEncoder_Tea and ConvDecoder_Tea.
    """
    def __init__(self, latent_size=16):
        super(TeapotAutoencoder, self).__init__()
        self.encoder = coders.ConvEncoder_Tea(latent_size=latent_size)
        self.decoder = coders.ConvDecoder_Tea(latent_size=latent_size)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon
    
    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(torch.load(path))

    def get_encoder_jacobian(self, x):
        """
        Returns the diagonal of the Jacobian wrt each input dimension, as done in your other classes.
        WARNING: For large images, this can be expensive. 
        """
        jacobian = torch.autograd.functional.jacobian(self.encoder, x, create_graph=True)
        # jacobian shape => (output_shape..., input_shape...), very large for images
        # The code below assumes your existing approach of extracting the diagonal. 
        # For conv-based models, you might want a different approach.
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)

    def get_decoder_jacobian(self, z):
        jacobian = torch.autograd.functional.jacobian(self.decoder, z, create_graph=True)
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)



class ObjectAutoencoder(nn.Module):
    """
    An autoencoder that uses ConvEncoder_Tea and ConvDecoder_Tea.
    """
    def __init__(self, latent_size=16):
        super(ObjectAutoencoder, self).__init__()
        self.encoder = coders.ConvEncoder_object(latent_size=latent_size)
        self.decoder = coders.ConvDecoder_object(latent_size=latent_size)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon
    
    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(torch.load(path))

    def get_encoder_jacobian(self, x):
        """
        Returns the diagonal of the Jacobian wrt each input dimension, as done in your other classes.
        WARNING: For large images, this can be expensive. 
        """
        jacobian = torch.autograd.functional.jacobian(self.encoder, x, create_graph=True)
        # jacobian shape => (output_shape..., input_shape...), very large for images
        # The code below assumes your existing approach of extracting the diagonal. 
        # For conv-based models, you might want a different approach.
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)

    def get_decoder_jacobian(self, z):
        jacobian = torch.autograd.functional.jacobian(self.decoder, z, create_graph=True)
        jacobian = jacobian.diagonal(dim1=0, dim2=2)
        return jacobian.permute(2, 0, 1)