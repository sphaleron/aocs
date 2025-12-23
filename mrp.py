import numpy as np
import eom

class EOM(eom.EOM):
    def kinematic(self, x):
        """Kinematic equation of motion.
        
        x = [w, p] rotation parametrization with MRPs"""
        w = x[0:3]
        p = x[3:6]
        
        xdot = np.zeros(6)
        xdot[3:6] = 1/4 * ((1 - np.dot(p, p)) * w + 2 * np.cross(p, w) + 2 * np.dot(p, w) * p)
        return xdot

    def regularize(self, x):
        """Switch to shadow set if the norm grows beyond unity."""
        
        p = x[3:6]
        p2 = np.dot(p, p)
        if p2 > 1.001:
            x[3:6] = -p / p2

if __name__ == "__main__":
    pass