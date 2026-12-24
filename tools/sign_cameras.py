import sys,json; sys.path.insert(0,'.'); import director as D
d=json.load(open(sys.argv[1])); d['sig']=D.camera_sig(); D.FILE.write_text(json.dumps(d,indent=1)); print(d['sig'],len(d['cams']))
