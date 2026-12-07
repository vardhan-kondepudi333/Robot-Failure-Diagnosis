"""Phase 10C workflow E (interface level): unsupported dataset, task and model requests are rejected without crashing."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from health_monitoring.registry_interface import MultiDatasetPredictionInterface
from dashboard.services import data_service as ds
iface = MultiDatasetPredictionInterface()
obs = ds.observation('uci_robot_execution_failures', 'LP1', 'LP1_000')
cases = {'unsupported dataset': ('not_a_dataset', 'LP1', obs, None),
         'unsupported task': ('additional_dataset_03', 'anomaly_detection', {}, None),
         'unsupported model id (UCI)': ('uci_robot_execution_failures', 'LP1', obs, 'fake_model'),
         'unsupported model id (KUKA)': ('additional_dataset_03', 'contact_classification', {}, 'fake_model'),
         'valid UCI LP1 request (control)': ('uci_robot_execution_failures', 'LP1', obs, None)}
out = {}
for name, (d, t, o, m) in cases.items():
    try:
        r = iface.predict(d, t, o, model_id=m)
        out[name] = {'prediction_status': r['prediction_status'], 'predicted_class': r['predicted_class'], 'message': (r['message'] or '')[:140]}
    except Exception as e:
        out[name] = {'exception': f'{type(e).__name__}: {e}'}
print(json.dumps(out, indent=1))
