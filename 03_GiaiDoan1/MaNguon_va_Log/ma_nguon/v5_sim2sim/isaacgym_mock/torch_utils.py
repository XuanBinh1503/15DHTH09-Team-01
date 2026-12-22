import torch

def normalize(x, eps=1e-9):
    return x / torch.norm(x, dim=-1, keepdim=True).clamp(min=eps)

def quat_apply(quat, vec):
    shape = vec.shape
    vec = vec.reshape(-1, 3)
    quat = quat.reshape(-1, 4)
    xyz = quat[:, :3]
    w = quat[:, 3:4]
    t = xyz.cross(vec, dim=-1) * 2
    return (vec + w * t + xyz.cross(t, dim=-1)).reshape(shape)

def quat_apply_yaw(quat, vec):
    quat = quat.clone()
    quat[:, :2] = 0
    quat = quat / torch.norm(quat, dim=-1, keepdim=True).clamp(min=1e-9)
    return quat_apply(quat, vec)

def quat_rotate(q, v):
    shape = v.shape
    q = q.reshape(-1, 4)
    v = v.reshape(-1, 3)
    q_w = q[:, -1:]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.bmm(q_vec.view(q.shape[0], 1, 3), v.view(v.shape[0], 3, 1)).squeeze(-1) * 2.0
    return (a + b + c).reshape(shape)

def quat_rotate_inverse(q, v):
    shape = v.shape
    q = q.reshape(-1, 4)
    v = v.reshape(-1, 3)
    q_w = q[:, -1:]
    q_vec = q[:, :3]
    a = v * (2.0 * q_w ** 2 - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * q_w * 2.0
    c = q_vec * torch.bmm(q_vec.view(q.shape[0], 1, 3), v.view(v.shape[0], 3, 1)).squeeze(-1) * 2.0
    return (a - b + c).reshape(shape)

def quat_mul(a, b):
    shape = a.shape
    a = a.reshape(-1, 4)
    b = b.reshape(-1, 4)
    x1, y1, z1, w1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    x2, y2, z2, w2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
    w = qq - ww + (z1 - y1) * (y2 - z2)
    x = qq - xx + (x1 + w1) * (x2 + w2)
    y = qq - yy + (w1 - z1) * (y2 + z2)
    z = qq - zz + (z1 + y1) * (w2 - x2)
    return torch.stack([x, y, z, w], dim=-1).view(shape)

def quat_conjugate(a):
    shape = a.shape
    a = a.reshape(-1, 4)
    return torch.cat((-a[:, :3], a[:, -1:]), dim=-1).view(shape)

def wrap_to_pi(angles):
    angles %= 2 * torch.pi
    angles -= 2 * torch.pi * (angles > torch.pi).float()
    return angles

def torch_rand_sqrt_float(lower, upper, shape, device):
    r = 2 * torch.rand(shape, device=device) - 1
    r = torch.sign(r) * torch.sqrt(torch.abs(r))
    return (upper - lower) / 2 * r + (upper + lower) / 2
