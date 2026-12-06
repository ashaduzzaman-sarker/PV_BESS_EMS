\* PV_BESS_MPC_15 *\
Minimize
OBJ: 0.005 battery_to_load_0 + 0.005 battery_to_load_1
 + 0.005 battery_to_load_2 + 0.005 battery_to_load_3 + 0.005 battery_to_load_4
 + 0.005 battery_to_load_5 + 0.005 battery_to_load_6 + 0.005 battery_to_load_7
 + 0.005 battery_to_load_8 + 0.001 curtailment_0 + 0.001 curtailment_1
 + 0.001 curtailment_2 + 0.001 curtailment_3 + 0.001 curtailment_4
 + 0.001 curtailment_5 + 0.001 curtailment_6 + 0.001 curtailment_7
 + 0.001 curtailment_8 + 0.185 grid_to_charge_0 + 0.205 grid_to_charge_1
 + 0.255 grid_to_charge_2 + 0.285 grid_to_charge_3 + 0.255 grid_to_charge_4
 + 0.205 grid_to_charge_5 + 0.155 grid_to_charge_6 + 0.125 grid_to_charge_7
 + 0.105 grid_to_charge_8 + 0.18 grid_to_load_0 + 0.2 grid_to_load_1
 + 0.25 grid_to_load_2 + 0.28 grid_to_load_3 + 0.25 grid_to_load_4
 + 0.2 grid_to_load_5 + 0.15 grid_to_load_6 + 0.12 grid_to_load_7
 + 0.1 grid_to_load_8 + 0.005 pv_to_charge_0 + 0.005 pv_to_charge_1
 + 0.005 pv_to_charge_2 + 0.005 pv_to_charge_3 + 0.005 pv_to_charge_4
 + 0.005 pv_to_charge_5 + 0.005 pv_to_charge_6 + 0.005 pv_to_charge_7
 + 0.005 pv_to_charge_8 - 0.08 pv_to_export_0 - 0.09 pv_to_export_1
 - 0.1 pv_to_export_2 - 0.1 pv_to_export_3 - 0.09 pv_to_export_4
 - 0.08 pv_to_export_5 - 0.06 pv_to_export_6 - 0.05 pv_to_export_7
 - 0.04 pv_to_export_8
Subject To
_C1: battery_energy_0 = 18.0000000339
_C10: battery_to_load_1 + grid_to_load_1 + pv_to_load_1 = 3.7852932995
_C11: - 5 charge_mode_1 + grid_to_charge_1 + pv_to_charge_1 <= 0
_C12: battery_to_load_1 + 5 charge_mode_1 <= 5
_C13: - 15 grid_mode_1 + grid_to_charge_1 + grid_to_load_1 <= 0
_C14: 10 grid_mode_1 + pv_to_export_1 <= 10
_C15: - battery_energy_1 + battery_energy_2 + 1.05263157895 battery_to_load_1
 - 0.95 grid_to_charge_1 - 0.95 pv_to_charge_1 = 0
_C16: curtailment_2 + pv_to_charge_2 + pv_to_export_2 + pv_to_load_2
 = 1.86977739224
_C17: battery_to_load_2 + grid_to_load_2 + pv_to_load_2 = 5.62384820445
_C18: - 5 charge_mode_2 + grid_to_charge_2 + pv_to_charge_2 <= 0
_C19: battery_to_load_2 + 5 charge_mode_2 <= 5
_C2: curtailment_0 + pv_to_charge_0 + pv_to_export_0 + pv_to_load_0 = 5.5
_C20: - 15 grid_mode_2 + grid_to_charge_2 + grid_to_load_2 <= 0
_C21: 10 grid_mode_2 + pv_to_export_2 <= 10
_C22: - battery_energy_2 + battery_energy_3 + 1.05263157895 battery_to_load_2
 - 0.95 grid_to_charge_2 - 0.95 pv_to_charge_2 = 0
_C23: curtailment_3 + pv_to_charge_3 + pv_to_export_3 + pv_to_load_3
 = 0.284694269807
_C24: battery_to_load_3 + grid_to_load_3 + pv_to_load_3 = 5.51204611698
_C25: - 5 charge_mode_3 + grid_to_charge_3 + pv_to_charge_3 <= 0
_C26: battery_to_load_3 + 5 charge_mode_3 <= 5
_C27: - 15 grid_mode_3 + grid_to_charge_3 + grid_to_load_3 <= 0
_C28: 10 grid_mode_3 + pv_to_export_3 <= 10
_C29: - battery_energy_3 + battery_energy_4 + 1.05263157895 battery_to_load_3
 - 0.95 grid_to_charge_3 - 0.95 pv_to_charge_3 = 0
_C3: battery_to_load_0 + grid_to_load_0 + pv_to_load_0 = 4
_C30: curtailment_4 + pv_to_charge_4 + pv_to_export_4 + pv_to_load_4 = 0
_C31: battery_to_load_4 + grid_to_load_4 + pv_to_load_4 = 4.97978553147
_C32: - 5 charge_mode_4 + grid_to_charge_4 + pv_to_charge_4 <= 0
_C33: battery_to_load_4 + 5 charge_mode_4 <= 5
_C34: - 15 grid_mode_4 + grid_to_charge_4 + grid_to_load_4 <= 0
_C35: 10 grid_mode_4 + pv_to_export_4 <= 10
_C36: - battery_energy_4 + battery_energy_5 + 1.05263157895 battery_to_load_4
 - 0.95 grid_to_charge_4 - 0.95 pv_to_charge_4 = 0
_C37: curtailment_5 + pv_to_charge_5 + pv_to_export_5 + pv_to_load_5
 = 0.0727393467601
_C38: battery_to_load_5 + grid_to_load_5 + pv_to_load_5 = 3.60116961962
_C39: - 5 charge_mode_5 + grid_to_charge_5 + pv_to_charge_5 <= 0
_C4: - 5 charge_mode_0 + grid_to_charge_0 + pv_to_charge_0 <= 0
_C40: battery_to_load_5 + 5 charge_mode_5 <= 5
_C41: - 15 grid_mode_5 + grid_to_charge_5 + grid_to_load_5 <= 0
_C42: 10 grid_mode_5 + pv_to_export_5 <= 10
_C43: - battery_energy_5 + battery_energy_6 + 1.05263157895 battery_to_load_5
 - 0.95 grid_to_charge_5 - 0.95 pv_to_charge_5 = 0
_C44: curtailment_6 + pv_to_charge_6 + pv_to_export_6 + pv_to_load_6
 = 0.267791682266
_C45: battery_to_load_6 + grid_to_load_6 + pv_to_load_6 = 2.78616049823
_C46: - 5 charge_mode_6 + grid_to_charge_6 + pv_to_charge_6 <= 0
_C47: battery_to_load_6 + 5 charge_mode_6 <= 5
_C48: - 15 grid_mode_6 + grid_to_charge_6 + grid_to_load_6 <= 0
_C49: 10 grid_mode_6 + pv_to_export_6 <= 10
_C5: battery_to_load_0 + 5 charge_mode_0 <= 5
_C50: - battery_energy_6 + battery_energy_7 + 1.05263157895 battery_to_load_6
 - 0.95 grid_to_charge_6 - 0.95 pv_to_charge_6 = 0
_C51: curtailment_7 + pv_to_charge_7 + pv_to_export_7 + pv_to_load_7
 = 0.178354741733
_C52: battery_to_load_7 + grid_to_load_7 + pv_to_load_7 = 2.5046995964
_C53: - 5 charge_mode_7 + grid_to_charge_7 + pv_to_charge_7 <= 0
_C54: battery_to_load_7 + 5 charge_mode_7 <= 5
_C55: - 15 grid_mode_7 + grid_to_charge_7 + grid_to_load_7 <= 0
_C56: 10 grid_mode_7 + pv_to_export_7 <= 10
_C57: - battery_energy_7 + battery_energy_8 + 1.05263157895 battery_to_load_7
 - 0.95 grid_to_charge_7 - 0.95 pv_to_charge_7 = 0
_C58: curtailment_8 + pv_to_charge_8 + pv_to_export_8 + pv_to_load_8 = 0
_C59: battery_to_load_8 + grid_to_load_8 + pv_to_load_8 = 2.13039242255
_C6: - 15 grid_mode_0 + grid_to_charge_0 + grid_to_load_0 <= 0
_C60: - 5 charge_mode_8 + grid_to_charge_8 + pv_to_charge_8 <= 0
_C61: battery_to_load_8 + 5 charge_mode_8 <= 5
_C62: - 15 grid_mode_8 + grid_to_charge_8 + grid_to_load_8 <= 0
_C63: 10 grid_mode_8 + pv_to_export_8 <= 10
_C64: - battery_energy_8 + battery_energy_9 + 1.05263157895 battery_to_load_8
 - 0.95 grid_to_charge_8 - 0.95 pv_to_charge_8 = 0
_C65: battery_energy_9 = 10
_C7: 10 grid_mode_0 + pv_to_export_0 <= 10
_C8: - battery_energy_0 + battery_energy_1 + 1.05263157895 battery_to_load_0
 - 0.95 grid_to_charge_0 - 0.95 pv_to_charge_0 = 0
_C9: curtailment_1 + pv_to_charge_1 + pv_to_export_1 + pv_to_load_1
 = 3.44207208432
Bounds
 4 <= battery_energy_0 <= 18
 4 <= battery_energy_1 <= 18
 4 <= battery_energy_2 <= 18
 4 <= battery_energy_3 <= 18
 4 <= battery_energy_4 <= 18
 4 <= battery_energy_5 <= 18
 4 <= battery_energy_6 <= 18
 4 <= battery_energy_7 <= 18
 4 <= battery_energy_8 <= 18
 4 <= battery_energy_9 <= 18
Binaries
charge_mode_0
charge_mode_1
charge_mode_2
charge_mode_3
charge_mode_4
charge_mode_5
charge_mode_6
charge_mode_7
charge_mode_8
grid_mode_0
grid_mode_1
grid_mode_2
grid_mode_3
grid_mode_4
grid_mode_5
grid_mode_6
grid_mode_7
grid_mode_8
End
