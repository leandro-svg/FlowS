import sys, tarfile, tempfile, os
from waymo_open_dataset.protos.motion_submission_pb2 import MotionChallengeSubmission
gz=sys.argv[1]
with tarfile.open(gz,'r:gz') as t:
    m=[x for x in t.getmembers() if x.name.endswith('.proto')][0]
    d=tempfile.mkdtemp(); t.extract(m,d); p=os.path.join(d,m.name)
s=MotionChallengeSubmission(); s.ParseFromString(open(p,'rb').read())
print("account_name       :", s.account_name)
print("unique_method_name :", s.unique_method_name)
print("authors            :", list(s.authors))
print("affiliation        :", s.affiliation)
print("method_link        :", getattr(s,'method_link',''))
print("description        :", getattr(s,'description',''))
print("submission_type    :", s.submission_type)
print("num scenarios      :", len(s.scenario_predictions))
