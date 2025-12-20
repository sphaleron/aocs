import numpy as np
import control

class MRPcontrol(control.Control):
    def kinematic(self, p, w):
        return 1/4 * ((1 - np.dot(p, p)) * w + 2 * np.cross(p, w) + 2 * np.dot(p, w) * p)

    def regularize(self, x):
        s2 = np.dot(x, x)
        if s2 > 1.001:
            x[:] = -x / s2

if __name__ == "__main__":
    pass