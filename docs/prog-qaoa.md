# Prog-QAOA für den Redispatch

Diese Notiz beschreibt, wie das Redispatch-Problem des One-Pagers (Aufgabe 2, gate-basierte QAOA ohne große Strafterme) mit **Prog-QAOA** gelöst wird: B. Bakó, A. Glos, Ö. Salehi, Z. Zimborás, _Prog-QAOA: Framework for resource-efficient quantum optimization through classical programs_, Quantum (2025), arXiv:2209.03386.

Die Idee von Prog-QAOA: Der Phasenoperator wird nicht Term für Term aus einem QUBO/Ising-Modell gebaut. Stattdessen schreibt man für Zielfunktion und Nebenbedingungen **klassische Programme**, kompiliert sie zu Schaltkreisen und nutzt dabei ein festes Muster: _Wert in ein Register rechnen → Z-Phase proportional zum Wert → zurückrechnen_. Das Paper gliedert das in vier Schritte. Die Abschnitte 1–4 folgen genau diesen Schritten.

Den Schaltkreis selbst, Block für Block mit einem durchgerechneten Beispiel, erklärt [prog-qaoa-schaltkreis.md](prog-qaoa-schaltkreis.md).

| Schritt (Paper, Abschn. 2)        | Datei                                                                   | Inhalt                                                                                           |
| --------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| 1 Problembeschreibung             | Abschnitt 1 dieses Dokuments (Text, kein Code)                          | Variablen, Zielfunktion, Nebenbedingungen                                                        |
| 2 Programmvorbereitung            | `examples/prog_qaoa/programs.py`                                        | Programme für C, W, O, D, Rampe, Wertebereich                                                    |
| 3 Schaltkreis-Implementierung     | `examples/prog_qaoa/circuits.py`                                        | Programme als PennyLane-Schaltkreise                                                             |
| 4 Mixer und Anfangszustand        | `examples/prog_qaoa/mixers.py`                                          | Variante X und Variante Grover                                                                   |
| Hilfsdatei (kein eigener Schritt) | `examples/prog_qaoa/encoding.py`                                        | Register-Layout (Binärkodierung), Basisindex ↔ Fahrplan, Zulässigkeitsprüfung, Laden der Instanz |
| Ausführen, Prüfen, Ressourcen     | `prog_qaoa.py`, `resources.py`, `test_prog_qaoa.py`, `draw_circuits.py` | QAOA-Lauf, Verifikation, Gatterzählung, Diagramme                                                |

![Eine Prog-QAOA-Schicht](figures/prog_qaoa/00_overview.svg)

---

## 1 Problembeschreibung

**Variablen.** Für jeden Zeitschritt t = 0, …, T−1 und Generator a = 0, …, n−1 wird ein Zustand z_{t,a} ∈ {0, …, k−1} gewählt. Prog-QAOA speichert jede Variable als **Integer-Register** mit b = ⌈log₂ k⌉ Qubits, nicht als One-Hot-Block mit k Qubits:

| Kodierung                 | Daten-Qubits | k=3, n=2, T=2 | k=5, n=3, T=2 |
| ------------------------- | ------------ | ------------- | ------------- |
| One-Hot-QUBO (Lee et al.) | n·k·T        | 12            | 30            |
| Prog-QAOA (binär)         | n·T·⌈log₂ k⌉ | 8             | 18            |

Register r = t·n + a, also dieselbe Reihenfolge (Zeit, Generator) wie die Zustands-Tupel von `RedispatchInstance`. Die Wires heißen `z_t,a[j]` (j = 0 ist das niederwertigste Bit); im Zustandsvektor ist der Basisindex big-endian über die Daten-Wires gelesen (PennyLane-Konvention, siehe `encoding.Layout`).

**Zielfunktion** (unverändert aus dem One-Pager, berechnet von `RedispatchInstance.evaluate`):

f(z) = μ_C·C(z) + μ_W·W(z) + μ_O·O(z) + λ_D·D(z)

- C = Σ_{t,a} c_a·p_{a,z_{t,a}} – Produktionskosten
- W = Σ_{t,a} sf·|p_{a,z_{t+1,a}} − p_{a,z_{t,a}}| – Schaltkosten
- O = Σ_{t,ℓ} [L_{t,ℓ}(z) ≥ M_{t,ℓ}] mit L_{t,ℓ} = Σ_a S_{ℓ,a}·p_{a,z_{t,a}} – Anzahl Überlastungen (Zielgröße, keine harte Nebenbedingung)
- D = Σ_t (P_t(z) − τ_t)² mit P_t = Σ_a p_{a,z_{t,a}} – weiche Nachfrage-Abweichung

**Nebenbedingungen.**

- Rampe (hart): |z_{t+1,a} − z_{t,a}| ≤ 1.
- Wertebereich: z_{t,a} < k. Nur nötig, wenn k keine Zweierpotenz ist, weil ein b-Bit-Register auch k, …, 2^b − 1 darstellen kann (bei k = 3 also den ungültigen Wert 3).
- Die One-Hot-Bedingung des QUBO entfällt: Ein Integer-Register hat immer genau einen Wert.

**Instanzen.** `encoding.load_instance` lädt wie `qubo_adapter.py` entweder eine JSON-Datei oder baut mit `RedispatchInstance.from_simbench` eine SimBench-Instanz (Lastfluss + `S.npy` → `reduce.py`). Referenzoptimum: Enumeration aller zulässigen Fahrpläne (`classical_solver.py`), zusätzlich MILP, wenn `gurobipy` installiert ist.

---

## 2 Programmvorbereitung

Für die Zielfunktion und jede Nebenbedingung gibt es ein klassisches Programm. Ein Nebenbedingungs-Programm liefert 0, wenn sie erfüllt ist, sonst einen positiven Wert. Die explizite pseudo-boolesche Form (QUBO/HOBO) wird nie gebraucht. Alle Programme stehen vektorisiert in `programs.py` und werden gegen `RedispatchInstance.evaluate` geprüft.

`yield v` bedeutet wie im Paper (Alg. 5): „wende eine Z-Phase proportional zu v an und rechne weiter“, ohne den Wert in einer Summe zu sammeln.

**Algorithmus 1 – Produktionskosten C** (exakt)

```
for t, a:
    for i in 0..k-1:
        if z[t,a] = i:  yield c_a · p[a,i]
```

**Algorithmus 2 – Schaltkosten W** (exakt)

```
for t in 0..T-2, a:
    for (i, j), i ≠ j:                        # Variante Grover: nur |i-j| = 1
        if z[t,a] = i and z[t+1,a] = j:  yield sf · |p[a,j] - p[a,i]|
```

In der Grover-Variante treten nur rampen-zulässige Paare auf, deshalb genügen die Nachbarpaare (wie im QUBO des Repos).

**Algorithmus 3 – gewichtete Festkomma-Summe** (Unterprogramm für O und D)

```
acc ← round(-target / Δ)                      # m-Bit-Zweierkomplement
for a in 0..n-1:
    flag ← [z[t,a] = i]  für das i, das z[t,a] hält
    if flag:  acc ← acc + round(w_a · p[a,i] / Δ)   (mod 2^m)
    uncompute flag
```

**Algorithmus 4 – Überlast O** (exakt nach Wahl von Δ)

```
for t, ℓ:
    acc ← Alg. 3 mit w = S[ℓ,·], target = M[ℓ,t]        # acc ≈ (L - M)/Δ
    yield [acc ≥ 0]                                    # Vorzeichenbit = 0
    uncompute acc
```

**Algorithmus 5 – Nachfrage D**

```
for t:
    acc ← Alg. 3 mit w = 1, target = τ_t               # acc ≈ (P - τ)/Δ
    yield (acc · Δ)²
    uncompute acc
```

**Algorithmus 6 – Rampe** (Strafprogramm, nur Variante X)

```
for t in 0..T-2, a:
    for i, j < k with |i - j| > 1:
        if z[t,a] = i and z[t+1,a] = j:  yield A
```

**Algorithmus 7 – Wertebereich** (Strafprogramm, nur Variante X, nur falls k ≠ 2^b)

```
for t, a:
    for i in k..2^b - 1:
        if z[t,a] = i:  yield A
```

### Festkomma-Auflösung (`choose_sum`)

O und D sind die einzigen Stellen, an denen reelle Zahlen in ein Register müssen. `choose_sum` wählt die Auflösung Δ und die Registerbreite m:

1. **Exaktes Gitter**: Sind alle Werte ganzzahlige Vielfache eines gemeinsamen Δ (ggT, z. B. 10 MW-Schritte in `small.json`), wird Δ = ggT verwendet. Dann ist die Rechnung exakt.
2. **Sonst** wird m erhöht, bis das Kriterium auf **allen** k^n Konfigurationen einer Zeitscheibe erfüllt ist. Das ist billig, weil O und D nur von z_t abhängen:
   - O: Der quantisierte Vorzeichentest muss überall gleich `L ≥ M` sein. **O ist damit exakt**, auch bei reellen SimBench-Daten.
   - D: Der Fehler von (P−τ)² darf höchstens `--d-tol` (Standard 10⁻³) mal dem größten Wert sein.

Ungültige Registerwerte addieren 0. Die Registerbreite deckt auch diese Fälle ab, es gibt also keinen Überlauf.

| Instanz                             | O                                                                   | D                                                                |
| ----------------------------------- | ------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `small.json`                        | Δ = 1, m = 6, exaktes Gitter                                        | Δ = 10 MW, m = 3, exakt                                          |
| `three_steps.json`                  | Δ = 1, m = 5, exakt                                                 | Δ = 5 MW, m = 3–4, exakt                                         |
| SimBench seed 1 (n=2, k=3, T=2)     | gerundet, m = 3–6, Vorzeichentest auf allen Konfigurationen geprüft | Δ = 2 MW, m = 11, exakt                                          |
| `simbench_seed7_T2.json` (n=3, k=5) | gerundet, m = 3–7, geprüft                                          | gerundet, m = 12, max. Fehler ≈ 1.6·10³ MW² bei Werten bis ≈ 10⁶ |

**Vergleich mit dem QUBO.** Das QUBO von Lee et al. kann die Indikatorfunktion [L ≥ M] nur über Hilfsterme annähern (`Q_O`). Das Programm rechnet O exakt. Auf allen geprüften Instanzen ist der maximale Fehler der Programme gegenüber `evaluate` für C, W und O gleich 0.

### Penalty A und Normierung

- Variante X: A = `--penalty` × (Spannweite von f auf den zulässigen Fahrplänen). Damit ist jede einzelne Verletzung teurer als jeder Unterschied zwischen zulässigen Fahrplänen. Variante Grover braucht kein A.
- Die Phase wird durch `scale` geteilt (Standardabweichung der Phasenwerte auf dem Träger des Anfangszustands), damit γ-Bereiche zwischen Instanzen vergleichbar sind. Konstante Verschiebungen sind eine globale Phase.

---

## 3 Schaltkreis-Implementierung

Jedes Programm wird zu einem Teilschaltkreis (`circuits.py`, PennyLane). Ancillas: **ein Akkumulator** `acc` (m Bits, Zweierkomplement, Vorzeichenbit zuerst) und **ein Flag-Qubit**. Beide werden von allen O- und D-Programmen nacheinander benutzt und danach jeweils wieder auf |0⟩ gesetzt.

| Baustein                  | PennyLane                                                                | Zweck                                                                                                     | Paper                        |
| ------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------- | ---------------------------- |
| `mc_phase(φ, wires, i)`   | `qml.ctrl(qml.PhaseShift)` mit offenen/geschlossenen Steuerungen         | `yield` eines Lookup-Werts: Phase e^{iφ} genau auf \|i⟩                                                   | Alg. 5                       |
| `eq_flag(wires, i, flag)` | `qml.MultiControlledX(control_values=bits(i))`                           | flag ⊕= [Register = i]                                                                                    | App. C.1                     |
| `weighted_sum`            | `qml.QFT`, `qml.PhaseAdder`, `qml.ctrl(…, flag)`, `qml.adjoint(qml.QFT)` | Alg. 3: Konstanten werden im Fourier-Raum als Phasen addiert, je Addition nur ein Steuer-Qubit (das Flag) | Abschn. 3.1, App. C          |
| `unweighted_sum`          | dieselben Gatter rückwärts, Subtraktion statt Addition                   | Uncompute von Alg. 3                                                                                      | Abschn. 2                    |
| `sign_phase(φ, acc)`      | `X · PhaseShift · X` auf dem Vorzeichenbit                               | Phase, falls acc ≥ 0                                                                                      | –                            |
| `square_phase(θ, acc)`    | `PhaseShift`, `ControlledPhaseShift`                                     | e^{−iθ·acc²}, exakt mit O(m²) Gattern                                                                     | Abschn. 2 („sum ↦ (sum−1)²“) |

`square_phase` nutzt, dass acc = Σ_j c_j b_j mit c_{m−1} = −2^{m−1} (Zweierkomplement) und b_j² = b_j gilt:

acc² = Σ_j c_j² b_j + 2 Σ_{j<l} c_j c_l b_j b_l.

Das ergibt eine Phase pro Bit und eine kontrollierte Phase pro Bit-Paar.

Jedes Programm ist ein `Block` (eigene `Operation`). In Diagrammen erscheint es als ein Kasten, für Simulation und Zählung zerfällt es in die Gatter oben. Der Phasenoperator ist

U_P(γ) = Π_Programme exp(−iγ·Gewicht·Wert/scale)

mit allen Ancillas am Ende wieder in |0⟩. Er wirkt also auf dem Datenregister wie diag(e^{−iγ f(z)/scale}). Das ist genau die Eigenschaft, die Prog-QAOA braucht, und sie wird getestet (siehe Verifikation).

| Phasenoperator, Variante X                     | Überlast-Programm O (t=0, ℓ=0)                           |
| ---------------------------------------------- | -------------------------------------------------------- |
| ![Schicht X](figures/prog_qaoa/01_layer_x.png) | ![O-Programm](figures/prog_qaoa/07_overload_O_t0_l0.png) |

Weitere Diagramme in `docs/figures/prog_qaoa/`: `03_eq_flag`, `04_cost_C`, `05_switch_W` (Variante Grover, nur Nachbarpaare), `05b_switch_W_x` (Variante X, alle Paare i ≠ j), `06_weighted_sum_O_t0_l0`, `08_demand_D_t0`, `09_square_phase`, `10_ramp`, `11_domain`.

---

## 4 Mixer und Anfangszustand

Das Paper erlaubt, Nebenbedingungen statt über Programme über Anfangszustand und Mixer abzudecken („reduce the set of constraints“). Beide Wege sind implementiert (`--variant x|grover|both`).

### Variante X – Nebenbedingungen als Programme

- Anfangszustand |+⟩^{⊗N} auf den Daten-Qubits (alle 2^{nTb} Registerwerte, auch ungültige).
- Mixer e^{−iβ Σ_q X_q} = RX(2β) auf jedem Daten-Qubit.
- Rampe und Wertebereich als Strafprogramme (Alg. 6, 7) im Phasenoperator.

### Variante Grover – Nebenbedingungen im Mixer

- U bereitet die **Gleichverteilung über alle rampen-zulässigen Fahrpläne** vor. Generatoren sind unabhängig, also U = ⊗_a U_a.
- U_a nutzt **Pfadzählung**. N_t(i) ist die Zahl zulässiger Fortsetzungen ab Zeit t mit z_t = i:
  N_{T−1}(i) = 1, N_t(i) = Σ_{|j−i|≤1, 0≤j<k} N_{t+1}(j).
  Register t = 0 erhält Amplituden ∝ √N_0(i) (`qml.MottonenStatePreparation`). Register t > 0 erhält, gesteuert auf z_{t−1} = i, Amplituden ∝ √N_t(j) für |j − i| ≤ 1 (`qml.ctrl(MottonenStatePreparation)`). Jeder zulässige Pfad hat dann die Amplitude 1/√(Σ_i N_0(i)).
- Grover-Mixer (Bärtschi & Eidenbenz): e^{−iβ|ψ₀⟩⟨ψ₀|} = U · (Phase e^{−iβ} auf |0…0⟩) · U†.
- Der Zustand verlässt nie den zulässigen Unterraum, deshalb entfallen Rampen- und Wertebereichs-Programme.

| Anfangszustand U (Variante Grover)              | Grover-Mixer                                           |
| ----------------------------------------------- | ------------------------------------------------------ |
| ![U_feas](figures/prog_qaoa/13_grover_init.png) | ![Grover-Mixer](figures/prog_qaoa/14_grover_mixer.png) |

**Kosten des zulässigen Anfangszustands** (One-Pager, Aufgabe 2): pro Generator ein Mottonen-Präparator auf b Qubits plus (T−1)·k kontrollierte Präparatoren mit b Steuer-Qubits. Der Aufwand ist also O(n·T·k·poly(b)), linear in T, weil die Rampe nur benachbarte Zeitschritte koppelt. Der Grover-Mixer braucht U und U† in **jeder** Schicht. Das ist der teuerste Teil dieser Variante (siehe Ressourcen).

---

## Simulation und Verifikation

**Diagonal-äquivalente Simulation.** Weil jedes Programm seine Ancillas zurückrechnet, simuliert `prog_qaoa.Simulator` nur die 2^{nTb} Daten-Amplituden: Phase diag(e^{−iγf/scale}), dann RX auf allen Daten-Qubits bzw. das Rang-1-Update ψ ← ψ − (1−e^{−iβ})·ψ₀⟨ψ₀|ψ⟩. Optimierer: COBYLA, ein Linear-Ramp-Start plus Zufallsstarts (wie im Baseline-Branch).

**Verifikation** (`pytest examples/prog_qaoa -q`, 15 Tests):

1. Programme = `evaluate` auf allen zulässigen Fahrplänen (`small`, `three_steps`, `simbench_seed7_T2`, beide Varianten).
2. Jeder Programm-Block einzeln als voller Schaltkreis (`default.qubit`): Ancillas wieder |0⟩ (Norm < 10⁻⁹), Phasen = e^{−iγ·Wert/scale}.
3. `feasible_prep` erzeugt exakt die Gleichverteilung über die 49 zulässigen Fahrpläne von `small.json`.
4. Voller QAOA-Schaltkreis (Daten + Ancillas) = diagonal-äquivalenter Simulator für p = 2.
5. Grover-Variante: Wahrscheinlichkeit außerhalb des zulässigen Unterraums < 10⁻²⁰.
6. Festkomma-Vorzeichentest exakt auf zufälligen reellen Daten.

`prog_qaoa.py --verify` wiederholt Punkt 4 mit den optimierten Parametern (|⟨Simulator|Schaltkreis⟩| = 1.000000000000, Ancilla-Norm ≈ 10⁻¹⁴).

---

## Ergebnisse

p = 3, 10 Starts, COBYLA 300 Iterationen, 1000 Shots. P(opt) ist die Wahrscheinlichkeit des exakten Optimums, Approx. = (f_max − E[f | zulässig])/(f_max − f_min) auf den zulässigen Fahrplänen.

| Instanz / Gewichte (C,W,O,D)                 | Optimum   | Variante | P(zulässig) | P(opt) | Approx. | Bester Shot |
| -------------------------------------------- | --------- | -------- | ----------- | ------ | ------- | ----------- |
| `small` Cost priority (1,0,0,100)            | 70        | X        | 0.951       | 0.030  | 0.855   | Rang 1/49   |
|                                              |           | Grover   | 1.000       | 0.071  | 0.929   | Rang 1/49   |
| `small` Overload priority (1,0,100,100)      | 110       | X        | 0.944       | 0.031  | 0.833   | Rang 1/49   |
|                                              |           | Grover   | 1.000       | 0.071  | 0.929   | Rang 1/49   |
| `small` Switching priority (1,10,100,100)    | 210       | X        | 0.949       | 0.041  | 0.856   | Rang 1/49   |
|                                              |           | Grover   | 1.000       | 0.071  | 0.929   | Rang 1/49   |
| SimBench seed 1, n=2, k=3, T=2 (1,0,100,100) | 2.809·10⁷ | X        | 0.925       | 0.054  | 0.753   | Rang 1/49   |
|                                              |           | Grover   | 1.000       | 0.076  | 0.972   | Rang 1/49   |

Beobachtungen:

- Die Grover-Variante ist **immer zulässig** und liefert ein besseres Approximationsverhältnis als X + Strafterme. Bei X gehen 5–8 % der Wahrscheinlichkeit auf unzulässige Zustände.
- Bei GM-QAOA hängt die Verteilung nur vom Energiespektrum ab: Zustände gleicher Energie haben dieselbe Amplitude. Deshalb sind die P(opt)-Werte auf `small` für verschiedene Gewichte fast gleich.
- Das exakte Optimum wird in allen Fällen unter 1000 Shots gefunden. Bei 49 zulässigen Fahrplänen ist das allerdings keine schwere Aufgabe.

### Ressourcen pro Schicht

Zerlegt in CNOT + Ein-Qubit-Gatter (`qml.specs`). Mehrfach gesteuerte Gatter werden ohne zusätzliche Work-Wires zerlegt. `small.json`, Overload priority:

| Block                                        | Qubits | Gatter | CNOT | Tiefe |
| -------------------------------------------- | -----: | -----: | ---: | ----: |
| C (Lookup-Phasen)                            |      8 |     56 |   16 |    12 |
| O, je (t,ℓ)                                  |     11 |    887 |  348 |   485 |
| D, je t                                      |     11 |    500 |  186 |   303 |
| Rampe (nur X)                                |      8 |    284 |   80 |   252 |
| Wertebereich (nur X)                         |      8 |     20 |    8 |     5 |
| X-Mixer                                      |      8 |      8 |    0 |     1 |
| Anfangszustand Grover (einmalig)             |      8 |   1146 |  356 |   951 |
| Grover-Mixer                                 |      8 |   3231 | 1056 |  2556 |
| **Schicht Prog-QAOA X**                      |     15 |   3142 | 1172 |  1814 |
| **Schicht Prog-QAOA Grover**                 |     15 |   6061 | 2140 |  4066 |
| **Schicht QUBO-Baseline** (One-Hot, X-Mixer) |     12 |    144 |   48 |    64 |

SimBench seed 1 (n=2, k=3, T=2): 8 Daten- + 12 Ancilla-Qubits (acc 11 Bits). Schicht X: 6668 Gatter / 2584 CNOT. Schicht Grover: 9587 / 3552. QUBO: 12 Qubits, 144 / 48.

**Einordnung.** Auf diesen winzigen Instanzen ist die One-Hot-QUBO-Schicht deutlich billiger. Prog-QAOA spart Daten-Qubits, braucht aber m+1 Ancillas und arithmetische Gatter. Die Vorteile von Prog-QAOA sind hier andere:

1. **O wird exakt** statt über eine QUBO-Näherung abgebildet.
2. **Keine One-Hot-Strafterme**, und in der Grover-Variante gar keine Strafterme.
3. Daten-Qubits wachsen mit log k statt k.
4. Die Arithmetik skaliert polynomiell in n und L. Das QUBO für O braucht dagegen Hilfsvariablen bzw. Approximationen.

Ob der Gatter-Overhead bei größeren Instanzen kippt, ist offen und gehört zu Aufgabe 4 (Skalierung).

### Vergleich mit QUBO-QAOA (Baseline)

Referenz ist das Standard-QAOA aus Branch `baseline-standard-x-mixer` (`qaoa_baseline.py`, Commit 77bc940). Es verwendet die One-Hot-Kodierung mit `build_qubo` und X-Mixer und setzt One-Hot und Rampe nur über Strafterme durch. Es nutzt denselben Optimierer (COBYLA, Linear-Ramp- plus Zufallsstarts) und dieselbe Definition von P(opt) und Approx. Das Strafgewicht ρ skaliert λ_hard (siehe Baseline-README). Angegeben ist jeweils die Spanne über ρ ∈ {adapter, 0.5, 1, 2}. Die Zufallsstarts der Baseline sind nur mit `--seed` reproduzierbar; ohne `--seed` schwanken ihre Werte von Lauf zu Lauf. Für `small` wurde deshalb `--seed 0` verwendet, für SimBench `--seed 1`.

**Gleiche Tiefe p = 3** (beide 10 Starts, 300 Iterationen):

| Instanz / Gewichte                | Ansatz           | P(zulässig) | P(opt)      | Approx.   |
| --------------------------------- | ---------------- | ----------- | ----------- | --------- |
| `small` Cost priority             | QUBO-QAOA        | 0.36–0.43   | 0.006–0.011 | 0.73–0.77 |
|                                   | Prog-QAOA X      | 0.951       | 0.030       | 0.855     |
|                                   | Prog-QAOA Grover | 1.000       | 0.071       | 0.929     |
| `small` Overload priority         | QUBO-QAOA        | 0.36–0.47   | 0.009–0.012 | 0.76–0.77 |
|                                   | Prog-QAOA X      | 0.944       | 0.031       | 0.833     |
|                                   | Prog-QAOA Grover | 1.000       | 0.071       | 0.929     |
| `small` Switching priority        | QUBO-QAOA        | 0.36–0.46   | 0.004–0.014 | 0.72–0.77 |
|                                   | Prog-QAOA X      | 0.949       | 0.041       | 0.856     |
|                                   | Prog-QAOA Grover | 1.000       | 0.071       | 0.929     |
| SimBench seed 1 (1,0,100,100)     | QUBO-QAOA        | 0.49–0.61   | 0.014–0.015 | 0.55–0.61 |
|                                   | Prog-QAOA X      | 0.925       | 0.054       | 0.753     |
|                                   | Prog-QAOA Grover | 1.000       | 0.076       | 0.972     |

Zum Vergleich die gleichverteilten Startzustände bei eindeutigem Optimum:

| Startzustand | P(zulässig) | P(opt) |
| --- | --- | --- |
| One-Hot | 49/4096 = 1.2 % | 0.02 % |
| binär (X) | 49/256 = 19 % | 0.4 % |
| Grover | 100 % | 2 % |

Ein großer Teil des Vorsprungs der X-Variante kommt also schon aus der kompakteren Kodierung: Es gibt weniger unzulässige Bitfolgen, die eine Strafe erst „wegdrücken“ muss.

**Gleiches Gatter-Budget.** Eine QUBO-Schicht ist 20–45× billiger, QUBO-QAOA könnte also tiefer laufen. Scan auf `small` Overload priority:
- QUBO-QAOA mit ρ = 2, 5 Starts, 1000 Iterationen;
- Prog-QAOA mit 10 Starts, 300 Iterationen.

Gatter nach Zerlegung, Grover inklusive einmaliger Zustandspräparation:

| Ansatz           |  p | Gatter gesamt | P(zulässig) | P(opt) | Approx. |
| ---------------- | -: | ------------: | ----------- | ------ | ------- |
| QUBO-QAOA        |  1 |           144 | 0.180       | 0.004  | 0.756   |
|                  |  3 |           432 | 0.606       | 0.013  | 0.760   |
|                  |  5 |           720 | 0.714       | 0.018  | 0.767   |
|                  |  6 |           864 | 0.669       | 0.014  | 0.759   |
|                  |  9 |          1296 | 0.703       | 0.015  | 0.760   |
|                  | 12 |          1728 | 0.873       | 0.013  | 0.753   |
| Prog-QAOA X      |  1 |          3142 | 0.828       | 0.022  | 0.817   |
|                  |  2 |          6284 | 0.941       | 0.023  | 0.820   |
|                  |  3 |          9426 | 0.944       | 0.031  | 0.833   |
| Prog-QAOA Grover |  1 |          7207 | 1.000       | 0.038  | 0.864   |
|                  |  2 |         13268 | 1.000       | 0.062  | 0.914   |
|                  |  3 |         19329 | 1.000       | 0.071  | 0.929   |

- QUBO-QAOA wird mit wachsendem p zwar zulässiger, stagniert aber ab p ≈ 5 bei P(opt) ≤ 0.018 und Approx. ≈ 0.75–0.77.
- Schon eine einzelne Prog-QAOA-Schicht ist besser.
- Bei *exakt* gleichem Budget (QUBO mit p > 20) wurde nicht gemessen.

**Bewertung.**

- **Qualität pro Schicht:** Im idealen, rauschfreien Simulator ist Prog-QAOA klar überlegen. Es erreicht rund 2,5–6,5× höhere P(opt) als die Baseline mit ihrem besten ρ, fast oder vollständig zulässige Ausgaben und ein besseres Approximationsverhältnis, und das auf beiden Instanzen und für alle drei Gewichtsfälle.
- **Hardware-Kosten:** Pro Schicht braucht Prog-QAOA etwa 25–45× mehr CNOTs (1172 bzw. 2140 gegenüber 48). Auf `small` sind es außerdem mehr Qubits insgesamt (15 statt 12), weil Ancillas hinzukommen.
  - Bei CNOT-Fehlerraten um 10⁻² (grobe Annahme für heutige Hardware) wäre ein Prog-QAOA-Lauf praktisch vollständig verrauscht. Die QUBO-Schicht mit 48 CNOTs ist dagegen ausführbar.
  - Routing-/SWAP-Overhead ist in keinem der beiden Ansätze mitgezählt.
- **Fazit:** Als Algorithmus ist Prog-QAOA konkurrenzfähig bis überlegen. Für NISQ-Hardware ist es das (noch) nicht; es ist ein Kandidat für fehlerkorrigierte Rechner. Offen sind Läufe mit Rauschmodell, größere Instanzen und mehr Seeds. Hier lief nur ein Seed, und die QUBO-Werte schwanken mit ρ und mit den Zufallsstarts.

Reproduzieren (Baseline-Skript aus dem anderen Branch in ein temporäres Verzeichnis holen):

```bash
mkdir -p /tmp/qaoa_xmixer && git show origin/baseline-standard-x-mixer:qaoa_baseline.py > /tmp/qaoa_xmixer/qaoa_baseline.py
PYTHONPATH=examples env/bin/python /tmp/qaoa_xmixer/qaoa_baseline.py examples/legacy/instances/small.json --case "Overload priority" --mode rho --p 3 --rhos adapter 0.5 1 2 --seed 0 --log /tmp/qaoa_xmixer/log.jsonl
PYTHONPATH=examples env/bin/python /tmp/qaoa_xmixer/qaoa_baseline.py examples/legacy/instances/small.json --case "Overload priority" --mode pscan --pmax 12 --rho 2 --maxiter 1000 --starts 5 --seed 0 --log /tmp/qaoa_xmixer/log.jsonl
PYTHONPATH=examples env/bin/python /tmp/qaoa_xmixer/qaoa_baseline.py --simbench --seed 1 --gens 2 --states 3 --T 2 --mode rho --p 3 --rhos adapter 0.5 1 2 --log /tmp/qaoa_xmixer/log.jsonl
```

---

## Einschränkungen

- **Festkomma**: O ist exakt, weil das Kriterium auf allen k^n Konfigurationen einer Zeitscheibe geprüft wird. Für große n (k^n > 2·10⁶) fällt `choose_sum` auf eine Schranke ohne Prüfung zurück, und `report()` weist darauf hin. D ist bei reellen Daten nur bis `--d-tol` genau. Das betrifft nur die Phase; Samples werden immer exakt mit `evaluate` bewertet.
- **Simulation**: QAOA wird diagonal-äquivalent simuliert. Der volle Schaltkreis wird nur bis `max_wires = 22` per Statevector geprüft.
- **Grover-Mixer**: Er kostet pro Schicht 2× die Zustandspräparation. Ein Mixer pro Generator (Paper, Max-K-Cut) wäre billiger, verlässt aber die exakte GM-QAOA-Form.
- **Kein LNN/Swap-Netzwerk** (Paper, Abschn. 4.2) und keine Parallelisierung der Programme (Abschn. 4.1). Die Programme laufen sequentiell auf einem gemeinsamen Akkumulator; das spart Qubits und kostet Tiefe.
- **MILP**: `gurobipy` ist in dieser Umgebung nicht installiert. Die Referenz ist die vollständige Enumeration.

## Ausführen

Umgebung (Python 3.12, aus dem Repo-Wurzelverzeichnis):

```bash
uv venv env --python 3.12
VIRTUAL_ENV=env uv pip install "numpy<2" scipy pennylane "simbench==1.4.0" "pandapower<3" "pandas<2.2" numba tqdm dimod dwave-samplers pytest matplotlib
```

Aus `examples/prog_qaoa/`:

```bash
python prog_qaoa.py ../legacy/instances/small.json --variant both --p 3 --verify --resources
python prog_qaoa.py --simbench --seed 1 --gens 2 --states 3 --T 2 --variant both --p 3 --verify --resources
python draw_circuits.py ../legacy/instances/small.json --trace
python -m pytest -q
```

| Option                                                   | Bedeutung                                        | Standard            |
| -------------------------------------------------------- | ------------------------------------------------ | ------------------- |
| `input` / `--simbench --seed --gens --states --T --grid` | Instanz wie in `qubo_adapter.py`                 | –                   |
| `--weights C W O D`, `--case`                            | Gewichte bzw. ein Fall aus der JSON              | alle Fälle der JSON |
| `--variant x\|grover\|both`                              | Mixer-Variante                                   | `both`              |
| `--p`, `--starts`, `--maxiter`                           | QAOA-Tiefe, Optimiererstarts, COBYLA-Iterationen | 3, 10, 300          |
| `--penalty`                                              | A = penalty × Spannweite von f (nur X)           | 1                   |
| `--d-tol`                                                | erlaubter relativer Fehler des Festkomma-D       | 10⁻³                |
| `--shots`                                                | Samples aus dem Endzustand                       | 1000                |
| `--verify`                                               | voller Schaltkreis vs. Simulator                 | aus                 |
| `--resources`                                            | Gatterzählung vs. QUBO-Baseline                  | aus                 |
| `--log`                                                  | Ergebnisse als JSON-Lines anhängen               | –                   |
