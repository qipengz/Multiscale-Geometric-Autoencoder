class SwissRoll():
    def __init__(self, n_samples=1000, noise=0.0, test_size=0.8, random_state=seed, hole=True):
        b = 0.1
        generator = np.random.RandomState(0)
        l = 1.5 + 13 * generator.uniform(size=5*n_samples)
        t = (np.log(b*l/np.sqrt(1+b**2)+1))/b
        x = np.exp(b*t) * np.cos(t)
        y = np.exp(b*t) * np.sin(t)
        z = -0.5 + 7 * generator.uniform(size=5*n_samples)
        self.X_whole = np.array([x, y, z]).T
        self.latent_whole = np.array([l, z]).T
        self.color_whole = t

        non_external_idx = (l > 2) & (l < 14) & (z > 0) & (z < 6)
        self.X_external = self.X_whole[~non_external_idx]
        self.latent_external = self.latent_whole[~non_external_idx]
        self.color_whole[~non_external_idx] = 0
        self.color_external = self.color_whole[~non_external_idx]

        if hole:
            hole_range = [2, 4, 3.5, 7, 9, 12.5]
            hole_idx = ((z > hole_range[0]) & \
                          (z < hole_range[1]) & \
                          (l > hole_range[2]) & \
                          (l < hole_range[3])) | \
                          ((z > hole_range[0]) & \
                          (z < hole_range[1]) & \
                          (l > hole_range[4]) & \
                          (l < hole_range[5]))
            self.color_whole[hole_idx] = 0
            self.X_hole, self.color_hole, self.latent_hole = self.X_whole[hole_idx], self.color_whole[hole_idx], self.latent_whole[hole_idx]
            use_idx = non_external_idx & ~hole_idx
            self.X, self.color, self.latent = self.X_whole[use_idx], self.color_whole[use_idx], self.latent_whole[use_idx]
            
        else:
            self.X, self.color, self.latent = self.X_whole[non_external_idx], self.color_whole[non_external_idx], self.latent_whole[non_external_idx]
        
        self.X, self.color, self.latent = self.X[:n_samples], self.color[:n_samples], self.latent[:n_samples]
        self.X_train, self.X_test, self.color_train, self.color_test, self.latent_train, self.latent_test = train_test_split(self.X, self.color, self.latent, test_size=test_size, random_state=random_state)

    def get_data(self, type='train'):
        if type == 'train':
            return self.X_train, self.color_train
        elif type == 'test':
            return self.X_test, self.color_test
        elif type == 'all':
            return self.X, self.color
        elif type == 'external':
            return self.X_external, self.color_external
        elif type == 'hole':
            return self.X_hole, self.color_hole
        elif type == 'whole':
            return self.X_whole, self.color_whole

data_swissroll = SwissRoll(n_samples=1000, noise=0.0, test_size=0.5, random_state=42, hole=True)
X, color = data_swissroll.get_data(type='all')
X_whole, color_whole = data_swissroll.get_data(type='whole')
X_train, color_train = data_swissroll.get_data(type='train')
X_test, color_test = data_swissroll.get_data(type='test')
GeoD, dist_list, indices = get_Distance_Mat(X_train, Geodesic=True, n_neighbors=5, n_neighbors_dist=5)
