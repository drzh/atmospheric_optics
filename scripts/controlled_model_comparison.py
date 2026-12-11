import math, json
from features.extraction import compute_features
from optics_models.halo import predict_halo,predict_parhelia
from optics_models.rainbow import predict_rainbow
from optics_models.corona import predict_solar_corona
from optics_models.scattering import predict_crepuscular_rays
from weather_sources.snapshots import _estimate_ice_presence_signal

def cot(t): return 1-math.exp(-t/5)
def f(w,h=30): return compute_features(w,{'elevation':h,'azimuth':180})
a={'cloud_cover_high':.9,'cloud_optical_thickness':cot(1),'ice_250mb':_estimate_ice_presence_signal(2e-5),'temp_250':-45}
base={'cloud_cover_high':.9,'cloud_optical_thickness':cot(1),'temp_250':-45}
r={}
r['A halo']=predict_halo(f(a));r['A parhelia']=predict_parhelia(f(a));r['B zero ice']=predict_halo(f({**base,'ice_250mb':_estimate_ice_presence_signal(0)}));r['B trace ice']=predict_halo(f({**base,'ice_250mb':_estimate_ice_presence_signal(1e-7)}));r['C zero COD support']=f({**a,'cloud_optical_thickness':0})['thin_cirrus'];r['C COD 1 support']=f(a)['thin_cirrus'];
for h in (20,45,60):r[f'D geometry {h}']=predict_halo(f(a,h),return_components=True).geometry
for t in (1,10,50):r[f'E rainbow COD {t}']=predict_rainbow(f({'precipitation':1,'cloud_optical_thickness':cot(t)},20))
r['F low overcast rainbow']=predict_rainbow(f({'cloud_cover_total':1,'cloud_cover_high':0,'humidity_250':30,'precipitation':.5},20))
for name,w in [('missing',{}),('uniform',{'cloud_cover_grid':[.5,.5]})]:r['G corona '+name]=predict_solar_corona(f({'cloud_optical_thickness':cot(.12),**w},30))
r['H crepuscular rays']=predict_crepuscular_rays(f({'cloud_cover_total':.5,'cloud_cover_high':0,'cloud_optical_thickness':cot(.02),'cloud_cover_low':.5,'cloud_variability':.5},6))
print(json.dumps(r))
