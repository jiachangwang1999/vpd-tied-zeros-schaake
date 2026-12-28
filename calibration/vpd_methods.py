"""Daily VPD (kPa). Inputs are Celsius and hPa; day d ends at 09:00."""
import numpy as np

def es(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))

def deficit(tx_prev, tn, p9_prev, p15_prev=None, method='awra'):
    if method not in ('aligned09', 'equal', 'awra'):
        raise ValueError(method)
    if method != 'aligned09' and p15_prev is None:
        raise ValueError('15:00 vapor pressure is required')
    if method == 'awra':
        # AWRA-L v7 section 3.1, Eqs 38 and 40. All pressures converted to kPa.
        ta = np.where(tn > tx_prev, tx_prev, 0.85 * tx_prev + 0.15 * tn)
        val = es(ta) - (0.2 * p9_prev + 0.8 * p15_prev) / 10.0
    else:
        ea = p9_prev if method == 'aligned09' else (p9_prev + p15_prev) * 0.5
        val = (es(tx_prev) + es(tn)) * 0.5 - ea / 10.0
    # Match the original Schaake implementation for every arm.
    return np.maximum(val, 0.0)
