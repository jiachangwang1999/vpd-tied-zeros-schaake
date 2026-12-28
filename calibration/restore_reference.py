"""Build validation inputs from the aligned grids and the archived SCC fit."""
from pathlib import Path
import datetime
import hashlib
import shutil
import sys
import netCDF4 as nc
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
import seasonal_calibration as s

SHA256 = "a2e2dab2d6fcbe1ba81cb0399343437e01adce57ca2492e1fdd1c26b83188382"

def extract():
    ref = ROOT / 'reference' / 'params.npz'
    if not ref.is_file():
        sys.exit('Missing reference/params.npz. Restore this file from the same release as the code.')
    if hashlib.sha256(ref.read_bytes()).hexdigest() != SHA256:
        sys.exit('Unexpected parameter file. Check the version of the archived fit.')
    out = Path(config.CALIB_DIR)
    paths = [out/k for k in ('params.npz','obs_te.npy','fc_te.npy')]
    if any(f.exists() for f in paths):
        sys.exit('Choose a new VPD_CALIB_DIR to avoid replacing an existing run.')
    with np.load(ref,allow_pickle=False) as z:
        sel=z['cols']
        np.testing.assert_array_equal(sel, np.arange(s.NL))
        assert str(z['solver'])=='profile_v1_joint_refit'
    with nc.Dataset(s.OBS_NC) as a, nc.Dataset(s.CTRL_NC) as b:
        for key in ['lat_land','lon_land']:
            np.testing.assert_allclose(a[key][:], b[key][:], rtol=0, atol=1e-5)
        for ds, offset in [(a,0),(b,s.CTRL_T0_NC)]:
            t=ds['time']
            dates=nc.num2date(t[s.TE0-offset:s.TE1-offset],t.units,
                             calendar=getattr(t,'calendar','standard'))
            assert len(dates)==731
            for day,value in enumerate(dates):
                assert datetime.date(value.year,value.month,value.day)==datetime.date(2024,1,1)+datetime.timedelta(days=day)
    for path, name, offset, dest in [
        (s.OBS_NC,'rainfall',0,paths[1]),
        (s.CTRL_NC,'ecmwf_tp',s.CTRL_T0_NC,paths[2])
    ]:
        data=np.lib.format.open_memmap(dest,mode='w+',dtype=np.float32,shape=(731,len(sel)))
        with nc.Dataset(path) as d:
            for day in range(0,731,32):
                last=min(day+32,731)
                values=np.asarray(d[name][s.TE0-offset+day:s.TE0-offset+last,:],np.float32)
                assert np.isfinite(values).all() and values.min()>=0
                data[day:last]=values
        data.flush()
        del data
    shutil.copyfile(ref,paths[0])
    print('Archived SCC fit and both validation arrays are ready.')

if __name__=='__main__':
    extract()
