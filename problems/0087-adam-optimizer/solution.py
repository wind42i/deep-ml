import numpy as np

def adam_optimizer(parameter, grad, m, v, t, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
    m_new=beta1*m+(1-beta1)*grad
    v_new=beta2*v+(1-beta2)*grad**2
    m_out=m_new/(1-beta1**t)
    v_out=v_new/(1-beta2**t)
    parameter_new=parameter-learning_rate*(m_out/(np.sqrt(v_out)+epsilon))
    return np.round(parameter_new,5), np.round(m_new,5), np.round(v_new,5)