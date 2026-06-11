import os
import time

STEPS = [
    ('Hexa-Pipeline Physics Extraction', 'parse_data'),
    ('Data Visualization Matrix', 'explore_data'),
    ('The 168-Pipeline Neural Architecture Search', 'train_model'),
    ('Architecture-Aware Global Optimization', 'optimize'),
    ('RFEA Hardware Calibration', 'rfea_calibration')
]

os.makedirs('results', exist_ok=True)
print("="*75)
print(" CEPS THRUSTER: 168-PIPELINE NEURAL ARCHITECTURE SEARCH (NAS)")
print("="*75)

for i, (label, module) in enumerate(STEPS, 1):
    print(f'\n>>> STEP {i}/{len(STEPS)}: {label}')
    t0 = time.time()
    try: exec(open(f'{module}.py', encoding='utf-8').read())
    except Exception as e:
        print(f"CRITICAL FAILURE in {module}.py: {e}")
        break
    print(f'    [Completed in {time.time()-t0:.2f}s]')

print(f'\n{"="*75}')
print(' ALL DATA/MODELS GENERATED. Launching Unified PIML Dashboard (predict_gui.py)...')
try: exec(open('predict_gui.py', encoding='utf-8').read())
except Exception as e: print(f"GUI closed or failed: {e}")