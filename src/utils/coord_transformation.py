import numpy as np

def apply_Thc_to_agent(sim, Thc: np.ndarray):
    agent = sim.get_agent(0) if hasattr(sim, "get_agent") else sim.agents[0]
    import quaternion as nq
    from habitat_sim.agent import AgentState
    
    R = np.asarray(Thc[:3, :3], dtype=np.float32)
    t = np.asarray(Thc[:3, 3], dtype=np.float32)
    q = nq.from_rotation_matrix(R)
    
    st = AgentState()
    st.position = t
    st.rotation = q
    agent.set_state(st)

# -------------------------------
# Geometry helpers
# -------------------------------
def make_Twc_gl_from_lookat(pos, target, up=np.array([0, 0, 1], dtype=np.float32)):
    pos = np.asarray(pos, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    
    fwd = target - pos
    fwd /= (np.linalg.norm(fwd) + 1e-8)
    
    z_cam = -fwd
    x_cam = np.cross(up, z_cam)
    x_cam /= (np.linalg.norm(x_cam) + 1e-8)
    y_cam = np.cross(z_cam, x_cam)
    
    R = np.stack([x_cam, y_cam, z_cam], axis=1)
    R[:, 0] *= -1.0
    R[:, 1] *= -1.0
    
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T
