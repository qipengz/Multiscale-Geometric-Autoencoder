from sklearn.utils import check_array, check_random_state
from sklearn.datasets import make_swiss_roll, make_s_curve
import numpy as np

def normalize(X):
    X -= X.mean(axis=0)#center the data
    X /= np.max(np.abs(X))#scale the data by the maximum absolute value
    return X

def make_data(dataset, n_samples=100, noise=0.0, random_state=None, normalization=True, width=1.0):
    if dataset == 'swiss_roll':
        X, t = make_swiss_roll(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 's_curve':
        X, t = make_s_curve(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'spiral_curve':
        X, t = make_spiral_curve(n_samples=n_samples, noise=noise, random_state=random_state, width=width)
    elif dataset == 'cube':
        X, t = make_cube(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'mobius':
        X, t = generate_mobius(n_samples=n_samples, random_state=random_state)
    elif dataset == 'circle':
        X, t = make_circle(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'flower':
        X, t = generate_flower(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'cross':
        X, t = make_cross(n_samples=n_samples, noise=noise, random_state=random_state)
    elif dataset == 'helix':
        X, t = make_helix(n_samples=n_samples, noise=noise, random_state=random_state)
    else:
        raise ValueError('Invalid dataset: %s' % dataset)
    if normalization:
        X = normalize(X)
    return X, t

def make_spiral_curve(n_samples=100, *, noise=0.0, random_state=None, width=1.0):

    generator = check_random_state(random_state)

    t = 2 * np.pi * (generator.uniform(size=(1, n_samples)))
    s = width * generator.uniform(size=(n_samples))
    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    X[:, 0] = np.sin(t)  * (1 + s)
    X[:, 1] = np.cos(t)  * (1 + s)
    X[:, 2] = t/3
    #X[:, 2] = 2.0 * generator.uniform(size=n_samples)
    X += noise * generator.standard_normal(size=(3, n_samples)).T
    t = np.squeeze(t)

    return X, t

def make_cube(n_samples=100, *, noise=0.0, random_state=None):

    generator = check_random_state(random_state)
    #generate 3d uniform random points
    X = generator.uniform(size=(n_samples, 3))
    X[:,0] = X[:,0] * 0.8
    X[:,1] = X[:,1] * 1
    X[:,2] = X[:,2] * 4

    return X, X[:,2]

def generate_mobius(n_samples=1000,random_state=None):
    # t = np.linspace(0, 2 * np.pi, n_samples)
    # w = np.linspace(-1, 1, n_samples)
    # t, w = np.meshgrid(t, w)
    # t = t.flatten()
    # w = w.flatten()
    generator = check_random_state(random_state)
    t = 2*np.pi*generator.uniform(size=(1,n_samples))
    w = generator.uniform(size=(n_samples))-0.5

    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    X[:, 0] = (1 + 0.5 * w * np.cos(t / 2)) * np.cos(t)
    X[:, 1] = (1 + 0.5 * w * np.cos(t / 2)) * np.sin(t)
    X[:, 2] = 0.5 * w * np.sin(t / 2)
    t = np.squeeze(t)

    return X, t

def make_circle(n_samples=1000, noise=0.0, random_state=None):
    generator = check_random_state(random_state)
    t = 2*np.pi*generator.uniform(size=(1,n_samples))
    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    noise = noise * generator.uniform(size=(n_samples))
    X[:, 0] = (1/2 + noise) * np.cos(t)
    X[:, 1] = (1/2 + noise) * np.sin(t)
    X[:, 2] = 0
    t = np.squeeze(t)

    return X, t

def generate_flower(n_samples=1000, noise=0.0, random_state=None):
    generator = np.random.RandomState(random_state)
    t = 2 * np.pi * generator.uniform(size=n_samples)
    edge = 1 + 0.5 * np.sin(6 * t)
    r = edge * generator.uniform(size=n_samples)
    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    X[:, 0] = r * np.cos(t)
    X[:, 1] = r * np.sin(t)
    X[:, 2] = (r)**4/3  # 设置 Z 坐标为 r 的平方
    X[:,0:2] += noise * generator.uniform(size=(2, n_samples)).T
    
    return X, t

def generate_uniform_excluding_region(n_samples=1000, exclude_region=((0.33, 0.67), (0.5, 1)), random_state=None):
    generator = np.random.RandomState(random_state)
    X = np.empty((0, 2), dtype=np.float64)
    
    while X.shape[0] < n_samples:
        # 生成更多的点
        new_points = generator.uniform([0,0], [1,1.5], (n_samples - X.shape[0], 2))
        
        # 过滤掉位于 [0.2, 0.8] x [0.2, 0.8] 区域内的点
        mask = np.logical_or.reduce((
            new_points[:, 0] < exclude_region[0][0],
            new_points[:, 0] > exclude_region[0][1],
            new_points[:, 1] < exclude_region[1][0],
            new_points[:, 1] > exclude_region[1][1]
        ))
        
        new_points = new_points[mask]
        
        # 将新生成的点添加到 X 中
        X = np.vstack((X, new_points))
    
    # 确保返回的点数为 n_samples
    return X[:n_samples], X[:, 0]

def make_cross(n_samples=1000, noise=0.0, random_state=None):
    generator = np.random.RandomState(random_state)
    X = np.empty((0, 3), dtype=np.float64)

    while X.shape[0] < n_samples:
        new_points = generator.uniform([-np.pi/2-0.5,-np.pi/2-0.5,0], [np.pi/2+0.5, np.pi/2+0.5,0], (n_samples - X.shape[0], 3))
        mask = np.logical_or.reduce((
            np.abs(new_points[:, 0]) < 0.25,
            np.abs(new_points[:, 1]) < 0.25
        ))
        new_points = new_points[mask]
        X = np.vstack((X, new_points))
    #X[:,2] = np.zeros(X.shape[0])

    for i in range(X.shape[0]):
        if X[i, 0] > 0.25:
            X[i, 2] = 1 - np.cos(X[i, 0]-0.25)
            X[i, 0] = np.sin(X[i, 0]-0.25) + 0.25
        elif X[i, 0] < -0.25:
            X[i, 2] = 1 - np.cos(-0.25-X[i, 0])
            X[i, 0] = -np.sin(-0.25-X[i, 0]) - 0.25
        elif X[i, 1] > 0.25:
            X[i, 2] = 1 - np.cos(X[i, 1]-0.25)
            X[i, 1] = np.sin(X[i, 1]-0.25) + 0.25
        elif X[i, 1] < -0.25:
            X[i, 2] = -1 + np.cos(-0.25-X[i, 1])
            X[i, 1] = -np.sin(-0.25-X[i, 1]) - 0.25
    return X[:n_samples], X[:n_samples, 2]

def make_torus(n_samples=1000, noise=0.0, random_state=None):
    generator = np.random.RandomState(random_state)
    X = np.empty((0, 3), dtype=np.float64)
    while X.shape[0] < n_samples:
        new_points = generator.uniform([-2*np.pi,-2*np.pi,0], [2*np.pi, 2*np.pi, 0], (n_samples - X.shape[0], 3))
        mask = np.logical_and.reduce((
            np.sqrt(new_points[:, 0]**2 + new_points[:, 1]**2) > 1.0,
            np.sqrt(new_points[:, 0]**2 + new_points[:, 1]**2) < 2.5
        ))
        new_points = new_points[mask]
        mask = np.logical_and.reduce((
            new_points[:, 0]/ np.sqrt(new_points[:, 0]**2 + new_points[:, 1]**2) > -1.0,
            new_points[:, 0]/ np.sqrt(new_points[:, 0]**2 + new_points[:, 1]**2) < 0.8
        ))
        new_points = new_points[mask]
        X = np.vstack((X, new_points))
    return X[:n_samples], X[:, 0]/ np.sqrt(X[:, 0]**2 + X[:, 1]**2)

def make_helix(n_samples=1000, noise=0.0, random_state=None):
    a = 3
    b = 1
    k = 10
    t = np.linspace(0, 2 * np.pi, n_samples)
    x = (a+b*np.cos(k*t))*np.cos(t)
    y = (a+b*np.cos(k*t))*np.sin(t)
    z = b*np.sin(k*t)
    X = np.column_stack((x, y, z))
    X += noise * np.random.randn(n_samples, 3)
    return X, t

def generate_points_polar(r_function, n_points):
    # r_function(theta)返回在角度theta处的半径
    theta = np.random.uniform(0, 2*np.pi, n_points)
    r = np.sqrt(np.random.uniform(0, 1, n_points)) * r_function(theta)
    
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    
    return np.column_stack((x, y))


def generate_clover(n_samples=10000, noise=0.0, random_state=None):
    generator = np.random.RandomState(random_state)
    t = generator.uniform(size=n_samples)
    w = 5 * 2*np.pi
    A = 0.9
    C = (A - A*np.cos(w))/w + 1
    F = (lambda x: (A - A*np.cos(w*x))/w/C + x/C)
    t = inversefunc(F, y_values=t) 
    r = (1 + A * np.sin(w * t))  * generator.uniform(size=n_samples)
    X = np.empty(shape=(n_samples, 3), dtype=np.float64)
    
    

    X[:, 0] = r * np.cos(2 * np.pi * t)
    X[:, 1] = r * np.sin(2 * np.pi * t)
    X[:, 2] = 0
    return X, t

def rotation_matrix(gamma, beta, alpha):
    """
    Return the rotation matrix associated with counterclockwise rotation about
    the given axis by theta radians.
    
    gamma
    beta
    alpha
    """
    return np.array([
        [np.cos(gamma)*np.cos(beta), -np.sin(gamma)*np.cos(alpha) + np.cos(gamma)*np.sin(beta)*np.sin(alpha), np.sin(gamma)*np.sin(alpha) + np.cos(gamma)*np.sin(beta)*np.cos(alpha)],
        [np.sin(gamma)*np.cos(beta), np.cos(gamma)*np.cos(alpha) + np.sin(gamma)*np.sin(beta)*np.sin(alpha), -np.cos(gamma)*np.sin(alpha) + np.sin(gamma)*np.sin(beta)*np.cos(alpha)],
        [-np.sin(beta), np.cos(beta)*np.sin(alpha), np.cos(beta)*np.cos(alpha)]
    ])

