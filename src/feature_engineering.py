import numpy as np

class FeatureEngineer:
    def extract(self, buffer):
        p = np.array([x["Power"] for x in buffer])
        v = np.array([x["Voltage"] for x in buffer])
        c = np.array([x["Current"] for x in buffer])
        pf = np.array([x["PF"] for x in buffer])

        return [
            p.mean(), p.std(), p.max(),
            v.mean(), v.std(),
            c.mean(),
            pf.mean(), pf.std()
        ]
