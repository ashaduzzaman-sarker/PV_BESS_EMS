
def test_battery_charging():
    capacity = 20
    initial_energy = 10
    charge_power = 5
    efficiency = 0.95
    dt = 1

    final_energy = (
        initial_energy
        + charge_power * efficiency * dt
    )

    final_soc = 100 * final_energy / capacity

    assert abs(final_soc - 73.75) < 1e-9


def test_battery_discharging():
    capacity = 20
    initial_energy = 10
    discharge_power = 5
    efficiency = 0.95
    dt = 1

    final_energy = (
        initial_energy
        - discharge_power / efficiency * dt
    )

    final_soc = 100 * final_energy / capacity

    assert abs(final_soc - 23.6842105263) < 1e-6


def test_battery_upper_limit():
    capacity = 20
    initial_soc = 0.90
    maximum_soc = 0.90

    assert initial_soc <= maximum_soc
    assert initial_soc == maximum_soc


if __name__ == "__main__":
    test_battery_charging()
    test_battery_discharging()
    test_battery_upper_limit()

    print("All battery equation tests passed.")
