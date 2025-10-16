import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision.utils import make_grid
def get_plot_range_and_center_2D(X):
    max_range = np.array([X[:, 0].ptp(), X[:, 1].ptp()]).max() / 2.0
    mid_x = (X[:, 0].max() + X[:, 0].min()) * 0.5
    mid_y = (X[:, 1].max() + X[:, 1].min()) * 0.5
    return max_range, mid_x, mid_y

def get_plot_range_and_center_3D(X):
    max_range = np.array([X[:, 0].ptp(), X[:, 1].ptp(), X[:, 2].ptp()]).max() / 2.0
    mid_x = (X[:, 0].max() + X[:, 0].min()) * 0.5
    mid_y = (X[:, 1].max() + X[:, 1].min()) * 0.5
    mid_z = (X[:, 2].max() + X[:, 2].min()) * 0.5
    return max_range, mid_x, mid_y, mid_z

def plot2D(fig, X, color, position, title, s=1):
    max_range, mid_x, mid_y = get_plot_range_and_center_2D(X)

    # equalize the aspect ratio of ax1
    ax = fig.add_subplot(position)
    ax.set_aspect('equal', adjustable='box')
    ax.scatter(X[:, 0], X[:, 1], c=color, s=s)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_xlim(mid_x - 1.1*max_range, mid_x + 1.1*max_range)
    ax.set_ylim(mid_y - 1.1*max_range, mid_y + 1.1*max_range)
    ax.set_title(title)

def plot3D(fig, X, color, position, title, s=1):
    max_range, mid_x, mid_y, mid_z = get_plot_range_and_center_3D(X)

    ax = fig.add_subplot(position, projection='3d')
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=color, s=s)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    ax.set_xlim(mid_x - 1.1*max_range, mid_x + 1.1*max_range)
    ax.set_ylim(mid_y - 1.1*max_range, mid_y + 1.1*max_range)
    ax.set_zlim(mid_z - 1.1*max_range, mid_z + 1.1*max_range)


def visualization(X, autoencoder, color, s=1):
    fig = plt.figure(figsize=(8, 8))
    lat = autoencoder.encoder(torch.from_numpy(X).float()).detach().numpy()
    recon = autoencoder.decoder(torch.from_numpy(lat).float()).detach().numpy()

    plot2D(fig, lat, color, 221, 'AE 2D Latent Space', s)
    if lat.shape[1] == 3:
        plot3D(fig, lat,  color, 222, 'AE 3D Latent Data', s)
    if recon.shape[1] == 3:
        plot3D(fig, recon,  color, 223, 'AE Reconstructed Data', s)
    if X.shape[1] == 3:
        plot3D(fig, X,  color, 224, 'Original Data', s)
    plt.show()


def visualize_test_reconstruction_and_latent(encoder, decoder, test_loader, device='cpu'):
    """
    1) Take the first test batch -> reconstruct -> show side-by-side original vs reconstructed
    2) Gather entire test set -> plot 2D latent scatter (if latent_dim=2).
    """

    encoder.eval()
    decoder.eval()

    # -------------------------------------------------------
    # Part A: Show reconstruction from the first test batch
    # -------------------------------------------------------
    with torch.no_grad():
        batch = next(iter(test_loader))
        test_imgs, color, idxs = batch  # e.g. shape (B, 3, H, W)
        test_imgs = test_imgs.to(device)

        z_test = encoder(test_imgs)
        x_recon = decoder(z_test)

        # Show side-by-side using make_grid
        orig_grid = make_grid(test_imgs.cpu(), nrow=4, pad_value=1)
        recon_grid= make_grid(x_recon.cpu(), nrow=4, pad_value=1)

        fig, axs = plt.subplots(1,2, figsize=(15,10))
        axs[0].imshow(np.transpose(orig_grid.numpy(), (1,2,0)))
        axs[0].set_title("Original")
        axs[0].axis('off')

        axs[1].imshow(np.transpose(recon_grid.numpy(), (1,2,0)))
        axs[1].set_title("Reconstructed")
        axs[1].axis('off')
        plt.show()

    # -------------------------------------------------------
    # Part B: Plot the entire test set in latent space (2D)
    # -------------------------------------------------------
    test_data_list, test_color_list = [], []
    for images, color_batch, _ in test_loader:
        test_data_list.append(images)
        test_color_list.append(color_batch)

    # shape: (N, C, H, W)
    X_test = torch.cat(test_data_list, dim=0)       
    color_test = torch.cat(test_color_list, dim=0)  

    with torch.no_grad():
        # run entire test set through encoder -> decoder
        X_test_gpu = X_test.to(device)
        z_all = encoder(X_test_gpu.float())
        x_all = decoder(z_all)

    # Convert to numpy for plotting
    lat_all = z_all.cpu().numpy()                # shape (N, latent_dim)
    recon_all = x_all.cpu().numpy()             # shape (N, C, H, W) or (N, d) 
    color_all = color_test.cpu().numpy()        # shape (N,)

    # If your latent dimension is 2, do a scatter plot
    if lat_all.shape[1] == 2:
        fig = plt.figure(figsize=(15, 5))
        ax1 = fig.add_subplot(121)
        sc = ax1.scatter(lat_all[:, 0], lat_all[:, 1], c=color_all, cmap='jet')
        ax1.set_xlabel('Latent Dim 1')
        ax1.set_ylabel('Latent Dim 2')
        ax1.set_title('AE 2D Latent Space')
        # plt.colorbar(sc, ax=ax1)
        plt.show()
    else:
        fig = plt.figure(figsize=(15, 5))
        ax1 = fig.add_subplot(121)
        sc = ax1.scatter(lat_all[:, 0], lat_all[:, 1], lat_all[:, 2], c=color_all, cmap='jet')
        # print(f"Latent dimension = {lat_all.shape[1]}, not 2D. Skipping scatter plot.")


def plot_distance_histogram(GeoD):
    distances = GeoD.flatten()
    
    # remove diagonal elements
    n = GeoD.shape[0]
    mask = ~np.eye(n, dtype=bool).flatten()
    distances = distances[mask]
    
    # plot histogram
    plt.figure(figsize=(5, 3))
    plt.hist(distances, bins=50, edgecolor='black')
    plt.title('distribution of pairwise distances')
    plt.xlabel('distance')
    plt.ylabel('number of pairs')
    plt.grid(True)
    plt.show()