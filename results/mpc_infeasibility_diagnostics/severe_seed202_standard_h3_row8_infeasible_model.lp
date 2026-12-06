\* PV_BESS_MPC_8 *\
Minimize
OBJ: 0.005 battery_to_load_0 + 0.005 battery_to_load_1
 + 0.005 battery_to_load_2 + 0.001 curtailment_0 + 0.001 curtailment_1
 + 0.001 curtailment_2 + 0.165 grid_to_charge_0 + 0.185 grid_to_charge_1
 + 0.185 grid_to_charge_2 + 0.16 grid_to_load_0 + 0.18 grid_to_load_1
 + 0.18 grid_to_load_2 + 0.005 pv_to_charge_0 + 0.005 pv_to_charge_1
 + 0.005 pv_to_charge_2 - 0.07 pv_to_export_0 - 0.08 pv_to_export_1
 - 0.08 pv_to_export_2 + 0.05 terminal_deviation_negative
 + 0.05 terminal_deviation_positive
Subject To
_C1: battery_energy_0 = 3.99999995763
_C10: battery_to_load_1 + grid_to_load_1 + pv_to_load_1 = 3.32532433965
_C11: - 5 charge_mode_1 + grid_to_charge_1 + pv_to_charge_1 <= 0
_C12: battery_to_load_1 + 5 charge_mode_1 <= 5
_C13: - 15 grid_mode_1 + grid_to_charge_1 + grid_to_load_1 <= 0
_C14: 10 grid_mode_1 + pv_to_export_1 <= 10
_C15: - battery_energy_1 + battery_energy_2 + 1.05263157895 battery_to_load_1
 - 0.95 grid_to_charge_1 - 0.95 pv_to_charge_1 = 0
_C16: curtailment_2 + pv_to_charge_2 + pv_to_export_2 + pv_to_load_2
 = 5.6201639948
_C17: battery_to_load_2 + grid_to_load_2 + pv_to_load_2 = 3.35971054019
_C18: - 5 charge_mode_2 + grid_to_charge_2 + pv_to_charge_2 <= 0
_C19: battery_to_load_2 + 5 charge_mode_2 <= 5
_C2: curtailment_0 + pv_to_charge_0 + pv_to_export_0 + pv_to_load_0 = 3.5
_C20: - 15 grid_mode_2 + grid_to_charge_2 + grid_to_load_2 <= 0
_C21: 10 grid_mode_2 + pv_to_export_2 <= 10
_C22: - battery_energy_2 + battery_energy_3 + 1.05263157895 battery_to_load_2
 - 0.95 grid_to_charge_2 - 0.95 pv_to_charge_2 = 0
_C23: battery_energy_3 + terminal_deviation_negative
 - terminal_deviation_positive = 10
_C3: battery_to_load_0 + grid_to_load_0 + pv_to_load_0 = 3.5
_C4: - 5 charge_mode_0 + grid_to_charge_0 + pv_to_charge_0 <= 0
_C5: battery_to_load_0 + 5 charge_mode_0 <= 5
_C6: - 15 grid_mode_0 + grid_to_charge_0 + grid_to_load_0 <= 0
_C7: 10 grid_mode_0 + pv_to_export_0 <= 10
_C8: - battery_energy_0 + battery_energy_1 + 1.05263157895 battery_to_load_0
 - 0.95 grid_to_charge_0 - 0.95 pv_to_charge_0 = 0
_C9: curtailment_1 + pv_to_charge_1 + pv_to_export_1 + pv_to_load_1
 = 5.00389685661
Bounds
 4 <= battery_energy_0 <= 18
 4 <= battery_energy_1 <= 18
 4 <= battery_energy_2 <= 18
 4 <= battery_energy_3 <= 18
Binaries
charge_mode_0
charge_mode_1
charge_mode_2
grid_mode_0
grid_mode_1
grid_mode_2
End
