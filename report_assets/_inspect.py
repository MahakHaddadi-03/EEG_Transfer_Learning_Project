import numpy as np
for p in ['outputs/cov_uda_B/selector_descriptors_bci2a_exclude.npz','outputs/cov_uda_B/selector_descriptors_openbmi_both.npz']:
 d=np.load(p); print(p,[(k,d[k].shape) for k in d.files])
