import torch

def odeint_custom(func, y0, t_grid, condition=None):
    """
    Solve dy/dt = func(y, t, condition) on t_grid using Euler integration.
    Args:
        func: Velocity function v(y, t, c)
        y0: Initial state s_0 [B, D]
        t_grid: Predicted timesteps [B, K]
        condition: Optional text condition c [B, D]
    Returns:
        y1: Final state s_1 [B, D]
    """
    # Euler steps
    y = y0
    b_size = y0.shape[0]
    num_steps = t_grid.shape[1]
    
    # We assume t_grid starts > 0 and ends < 1
    # Initial time is t=0
    t_prev = torch.zeros(b_size, device=y0.device)
    
    for i in range(num_steps):
        t_curr = t_grid[:, i]
        dt = (t_curr - t_prev).unsqueeze(-1)
        
        # Calculate velocity at current state
        v = func(y, t_curr, condition)
        
        # Update state
        y = y + v * dt
        
        t_prev = t_curr
        
    return y
