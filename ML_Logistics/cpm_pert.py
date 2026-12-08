"""
Proyecto Integrador I - Bloque C
ML-logistic: Consola Web ML-Nav & Logistics (Mercado Libre)
Análisis CPM, PERT y Simulación de Monte Carlo (VERSIÓN SIN LIBRERÍAS EXTERNAS)
"""

import math
import random

def main():
    # 1. Definición de actividades según la presentación (actualizado a Postgres)
    actividades = [
        {
            "id": "Postgres",
            "nombre": "Modelo Postgres para cajones",
            "a": 3,
            "m": 5,
            "b": 10,
            "predecesores": []
        },
        {
            "id": "API",
            "nombre": "API Backend de asignación",
            "a": 4,
            "m": 6,
            "b": 11,
            "predecesores": ["Postgres"]
        },
        {
            "id": "Tablero",
            "nombre": "Tablero Web",
            "a": 5,
            "m": 8,
            "b": 14,
            "predecesores": []
        }
    ]

    # 2. Cálculos de PERT Analítico
    for act in actividades:
        act["te"] = (act["a"] + 4 * act["m"] + act["b"]) / 6.0
        act["sigma"] = (act["b"] - act["a"]) / 6.0
        act["varianza"] = act["sigma"] ** 2

    # 3. Método de la Ruta Crítica (CPM)
    # Pasada hacia adelante (IT, TT)
    tt_dict = {}
    for act in actividades:
        preds = act["predecesores"]
        it = max([tt_dict[p] for p in preds]) if preds else 0.0
        tt = it + act["te"]
        tt_dict[act["id"]] = tt
        act["IT"] = it
        act["TT"] = tt

    duracion_total_esperada = max(tt_dict.values())

    # Pasada hacia atrás (TL, IL)
    sucesores = {act["id"]: [] for act in actividades}
    for act in actividades:
        for p in act["predecesores"]:
            sucesores[p].append(act["id"])

    il_dict = {}
    for act in reversed(actividades):
        act_id = act["id"]
        sucs = sucesores[act_id]
        tl = min([il_dict[s] for s in sucs]) if sucs else duracion_total_esperada
        il = tl - act["te"]
        il_dict[act_id] = il
        act["IL"] = il
        act["TL"] = tl
        act["Holgura"] = tl - act["TT"]
        act["Es_Critica"] = abs(act["Holgura"]) < 1e-6

    # Imprimir Tabla Resumen
    print("=" * 75)
    print("   RESUMEN DE ACTIVIDADES, CPM Y PERT (TIEMPOS EN DÍAS)")
    print("=" * 75)
    header = f"{'ID':<8} {'Nombre':<28} {'a':<3} {'m':<3} {'b':<3} {'te':<6} {'σ':<6} {'Holgura':<8} {'Crítica'}"
    print(header)
    print("-" * 75)
    for act in actividades:
        crit_str = "Sí" if act["Es_Critica"] else "No"
        print(f"{act['id']:<8} {act['nombre']:<28} {act['a']:<3} {act['m']:<3} {act['b']:<3} {act['te']:<6.2f} {act['sigma']:<6.2f} {act['Holgura']:<8.2f} {crit_str}")
    print("\n")

    # 4. Análisis PERT Analítico de la Ruta Crítica
    act_criticas = [act for act in actividades if act["Es_Critica"]]
    te_critico_sum = sum(act["te"] for act in act_criticas)
    var_critico_sum = sum(act["varianza"] for act in act_criticas)
    sigma_critico_sum = math.sqrt(var_critico_sum)

    def norm_cdf(z_val):
        return 0.5 * (1.0 + math.erf(z_val / math.sqrt(2.0)))

    print("=" * 75)
    print("                ANÁLISIS PERT ANALÍTICO")
    print("=" * 75)
    print(f"Ruta crítica identificada: {' -> '.join(act['id'] for act in act_criticas)}")
    print(f"Suma de tiempos esperados (Σte): {te_critico_sum:.2f} días")
    print(f"Varianza acumulada (Σσ²): {var_critico_sum:.2f}")
    print(f"Desviación estándar acumulada (σ): {sigma_critico_sum:.2f}")

    dias_objetivo = 13.5
    z = (dias_objetivo - te_critico_sum) / sigma_critico_sum
    prob_pert = norm_cdf(z) * 100
    print(f"Probabilidad PERT de terminar en ≤ {dias_objetivo} días: {prob_pert:.2f}%\n")

    # 5. Simulación de Monte Carlo con Distribución Beta-PERT
    print("=" * 75)
    print("        SIMULACIÓN DE MONTE CARLO (10,000 ITERACIONES)")
    print("=" * 75)

    def sample_beta_pert(a, m, b):
        if a == b:
            return float(a)
        alpha = 1.0 + 4.0 * (m - a) / (b - a)
        beta = 1.0 + 4.0 * (b - m) / (b - a)
        return a + (b - a) * random.betavariate(alpha, beta)

    N_SIMS = 10000
    random.seed(42)

    duraciones_proyecto = []
    exitos = 0

    # Mapeo rápido de actividades
    act_map = {act["id"]: act for act in actividades}

    for _ in range(N_SIMS):
        t_postgres = sample_beta_pert(act_map["Postgres"]["a"], act_map["Postgres"]["m"], act_map["Postgres"]["b"])
        t_api = sample_beta_pert(act_map["API"]["a"], act_map["API"]["m"], act_map["API"]["b"])
        t_tablero = sample_beta_pert(act_map["Tablero"]["a"], act_map["Tablero"]["m"], act_map["Tablero"]["b"])

        dur_ruta1 = t_postgres + t_api
        dur_ruta2 = t_tablero

        dur_total = max(dur_ruta1, dur_ruta2)
        duraciones_proyecto.append(dur_total)

        if dur_total <= dias_objetivo:
            exitos += 1

    duracion_promedio = sum(duraciones_proyecto) / N_SIMS
    prob_mc = (exitos / N_SIMS) * 100

    print(f"Duración promedio simulada del proyecto: {duracion_promedio:.2f} días")
    print(f"Probabilidad Monte Carlo de terminar en ≤ {dias_objetivo} días: {prob_mc:.2f}%")
    print("=" * 75)

if __name__ == "__main__":
    main()
