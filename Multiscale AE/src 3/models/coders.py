import torch.nn as nn
import torch
#create the encoder and decoder

class Encoder(nn.Module):
    def __init__(self, input_size=3, hidden_layer_size=512, latent_size=2):
        super(Encoder, self).__init__()
        #if dropout_prob is real number
        self.latent_size = latent_size
        self.hidden = nn.Sequential(
            nn.Linear(input_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            # nn.Linear(hidden_layer_size, hidden_layer_size),
            # nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            #nn.Linear(hidden_layer_size, latent_size),
        )
        self.layer_out = nn.Linear(hidden_layer_size, self.latent_size)

    def forward(self, x):
        x = self.hidden(x)
        z = self.layer_out(x)
        return z

class Decoder(nn.Module):
    def __init__(self, latent_size=2, hidden_layer_size=512, output_size=3):
        super(Decoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),
            # nn.Linear(hidden_layer_size, hidden_layer_size),
            # nn.ELU(),
            nn.Linear(hidden_layer_size, hidden_layer_size),
            nn.ELU(),

            nn.Linear(hidden_layer_size, output_size),
        )

    def forward(self, x):
        x = self.decoder(x)
        return x

class ConvNet64(nn.Module):
    def __init__(
        self, in_chan=1, out_chan=64, nh=32,  out_activation="linear", activation="relu"
    ):
        """nh: determines the numbers of conv filters"""
        super(ConvNet64, self).__init__()
        self.conv1 = nn.Conv2d(in_chan, nh, kernel_size=4, bias=True, stride=2, padding=1)
        self.conv2 = nn.Conv2d(nh, nh, kernel_size=4, bias=True, stride=2, padding=1)
        self.conv3 = nn.Conv2d(nh, 2*nh, kernel_size=4, bias=True, stride=2, padding=1)
        self.conv4 = nn.Conv2d(2*nh, 2*nh, kernel_size=4, bias=True, stride=2, padding=1)
        self.conv5 = nn.Conv2d(2*nh, 4*nh, kernel_size=4, bias=True, stride=1)
        self.fc1 = nn.Conv2d(4*nh, out_chan, kernel_size=1, bias=True)
        self.in_chan, self.out_chan = in_chan, out_chan
        self.out_activation = out_activation
        self.activation = activation
        if activation == "relu":
            act = nn.ReLU
        elif activation == "leakyrelu":
            def act():
                return nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            raise ValueError

        layers = [
            self.conv1,
            act(),
            self.conv2,
            act(),
            self.conv3,
            act(),
            self.conv4,
            act(),
            self.conv5,
            act(),
            self.fc1,
        ]

        if self.out_activation == "tanh":
            layers.append(nn.Tanh())
        elif self.out_activation == "sigmoid":
            layers.append(nn.Sigmoid())

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = self.net(x)
        if len(x.size()) == 4:
            return x.squeeze(2).squeeze(2)
        elif len(x.size()) == 3:
            return x.squeeze(1).squeeze(1)
    
    
class DeConvNet64(nn.Module):
    def __init__(
        self,
        in_chan=1,
        out_chan=1,
        nh=32,
        out_activation="sigmoid",
        activation="relu",
    ):
        """nh: determines the numbers of conv filters"""
        super(DeConvNet64, self).__init__()
        self.fc1 = nn.ConvTranspose2d(in_chan, 4*nh, kernel_size=1, bias=True)
        self.conv1 = nn.ConvTranspose2d(4*nh, 2*nh, kernel_size=4, bias=True)
        self.conv2 = nn.ConvTranspose2d(2*nh, 2*nh, kernel_size=4, stride=2, padding=1, bias=True)
        self.conv3 = nn.ConvTranspose2d(2*nh, nh, kernel_size=4, stride=2, padding=1, bias=True)
        self.conv4 = nn.ConvTranspose2d(nh, nh, kernel_size=4, stride=2, padding=1, bias=True)
        self.conv5 = nn.ConvTranspose2d(nh, out_chan, kernel_size=4, stride=2, padding=1, bias=True)
        self.in_chan, self.out_chan = in_chan, out_chan
        self.out_activation = out_activation
        self.activation = activation
        if activation == "relu":
            act = nn.ReLU
        elif activation == "leakyrelu":
            def act():
                return nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else:
            raise ValueError

        layers = [
            self.fc1,
            act(),
            self.conv1,
            act(),
            self.conv2,
            act(),
            self.conv3,
            act(),
            self.conv4,
            act(),
            self.conv5,
        ]

        if self.out_activation == "tanh":
            layers.append(nn.Tanh())
        elif self.out_activation == "sigmoid":
            layers.append(nn.Sigmoid())

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        if len(x.size()) == 1:
            x = x.unsqueeze(1).unsqueeze(1)
        elif len(x.size()) == 2:
            x = x.unsqueeze(2).unsqueeze(2)     
        x = self.net(x)
        return x


class ConvEncoder_Tea(nn.Module):
    """
    Simple example: Convolution -> MaxPool -> Flatten -> MLP
    for an image input of shape [3, 76, 128].
    """
    def __init__(self, latent_size=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # => [32, 38, 64]
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)    # => [64, 19, 32]
        )
        # flatten size = 64 * 19 * 32 = 38912
        self.fc = nn.Sequential(
            nn.Linear(64*19*32, 400),
            nn.ReLU(),
            nn.Linear(400, latent_size)
        )

    def forward(self, x):
        """
        x shape: (B,3,76,128)
        returns latent z: (B, latent_size)
        """
        z = self.conv(x)              # => (B,64,19,32)
        z = z.view(z.size(0), -1)     # flatten => (B, 38912)
        z = self.fc(z)                # => (B, latent_size)
        return z


class ConvDecoder_Tea(nn.Module):
    """
    Mirrors the ConvEncoder: MLP -> reshape -> conv-transpose 
    to reconstruct shape [3, 76, 128].
    """
    def __init__(self, latent_size=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_size, 400),
            nn.ReLU(),
            nn.Linear(400, 64*19*32),
            nn.ReLU()
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),  # => [32, 38, 64]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=2, stride=2),   # => [3, 76, 128]
            nn.Sigmoid()
        )

    def forward(self, z):
        """
        z shape: (B, latent_size)
        returns reconstructed x: (B,3,76,128)
        """
        x = self.fc(z)  # => (B, 64*19*32)
        x = x.view(-1, 64, 19, 32)  # => (B,64,19,32)
        x = self.deconv(x)          # => (B,3,76,128)
        return x





class ConvEncoder_object(nn.Module):
    def __init__(self, latent_size=2):
        super().__init__()
        # For 64x64: 2 conv blocks
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),   # => [32, 32, 32]
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)    # => [64, 16, 16]
        )
        # Flatten => 64*16*16 = 16384
        self.fc = nn.Sequential(
            nn.Linear(64*16*16, 256),
            nn.ReLU(),
            nn.Linear(256, latent_size)
        )

    def forward(self, x):
        # x shape: (B,3,64,64)
        z = self.conv(x)
        z = z.view(z.size(0), -1)  # flatten
        z = self.fc(z)             # => (B, latent_size)
        return z

class ConvDecoder_object(nn.Module):
    def __init__(self, latent_size=2):
        super().__init__()
        # We'll reverse the flatten dimension 64*16*16 = 16384
        self.fc = nn.Sequential(
            nn.Linear(latent_size, 256),
            nn.ReLU(),
            nn.Linear(256, 64*16*16),
            nn.ReLU()
        )
        # Deconvolution blocks
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),  # => [32, 32, 32]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=2, stride=2),   # => [3, 64, 64]
            nn.Sigmoid()
        )

    def forward(self, z):
        # z shape: (B, latent_size)
        x = self.fc(z)                # => (B, 64*16*16)
        x = x.view(-1, 64, 16, 16)    # => (B,64,16,16)
        x = self.deconv(x)            # => (B,3,64,64)
        return x


