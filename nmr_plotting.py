"""Visualización de espectros NMR con asignación átomo→pico.

Poné este archivo en la MISMA carpeta que el notebook e importá lo que uses:

    from nmr_plotting import (build_formula_index, list_formula, query_nmr,
                              print_nmr_report, describe_nmr_record,
                              plot_assigned_spectrum, plot_assigned_vertical,
                              plot_assignment_table, plot_formula_grid)

plot_assigned_spectrum -> estructura | espectro lado a lado (moléculas chicas).
plot_assigned_vertical -> estructura arriba | espectro abajo (moléculas grandes).
plot_assignment_table  -> tabla ppm/Int./Asign. + estructura (ideal 13C).
plot_formula_grid      -> grilla de varias moléculas de una fórmula, con índice.

Las funciones que consultan datos reciben el DataFrame como argumento `data`
(un módulo no ve las variables del notebook como df_clean).

QUÉ ES EXACTO vs APROXIMADO:
  • Agrupar átomos equivalentes y numerar la estructura  -> EXACTO (simetría RDKit).
  • QUÉ shift corresponde a QUÉ número (el orden)         -> HEURÍSTICO.
    Regla: mayor desapantallamiento ≈ átomo más central (menor distancia topológica).
    Válido para alifáticos; con aromáticos/carbonilos puede fallar -> se marca como tentativo.
"""
import io
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import image as mpimg
from rdkit import Chem
from rdkit.Chem import rdmolops
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

__NMR_PLOTTING_VERSION__ = 'v6_nocache_explicit_H_labels'

# (rango_ppm, ancho_de_linea) por núcleo. Único lugar donde se define.
_NUC_DEFAULTS = {
    '13C': ((-10, 220), 0.4), '1H': ((-1, 12), 0.02),
    '19F': ((-300, 50), 0.5), '31P': ((-50, 250), 0.5), '15N': ((-50, 950), 1.0),
}


# ----------------------------------------------------------------------------- helpers básicos
def _nuc_key(nmr_type):
    return str(nmr_type).replace('NMR', '').strip()

def _shifts(spec):
    return [p[0] for p in spec] if spec else []

def _has_peaks(s):
    return hasattr(s, '__len__') and len(s) > 0

def _lorentz(x, c, hw):
    return hw**2 / ((x - c)**2 + hw**2)

def _smiles_to_formula(smi):
    if not isinstance(smi, str):
        return None
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m else None


# ----------------------------------------------------------------------------- núcleo de la asignación
def _equiv_groups(work, nucleus):
    """Grupos de átomos equivalentes (simetría), ordenados por centralidad topológica.
    Devuelve lista de listas de atom_idx. Un único lugar que calcula esto."""
    target = 'C' if nucleus == '13C' else ('H' if nucleus == '1H' else None)
    if target is None:
        return []
    ranks = list(Chem.CanonicalRankAtoms(work, breakTies=False))
    groups = defaultdict(list)
    for a in work.GetAtoms():
        if a.GetSymbol() == target:
            groups[ranks[a.GetIdx()]].append(a.GetIdx())
    group_list = list(groups.values())
    if group_list:
        dmat = rdmolops.GetDistanceMatrix(work)
        group_list.sort(key=lambda idxs: dmat[idxs[0]].sum())
    return group_list


def assign_groups(smiles, shifts, nucleus):
    """Empareja cada pico con un grupo de átomos equivalentes.
    Devuelve (assignments, clean, work_mol):
      assignments = [(shift, [atom_idxs], group_label), ...]
      clean       = True si nº grupos == nº picos."""
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None, None
    work = Chem.AddHs(m) if nucleus == '1H' else m
    group_list = _equiv_groups(work, nucleus)
    if not group_list:
        return [], None, work
    shifts_sorted = sorted(shifts, reverse=True)
    assignments = []
    for i, sh in enumerate(shifts_sorted):
        if i < len(group_list):
            assignments.append((sh, group_list[i], i + 1))
        else:
            assignments.append((sh, [], None))
    return assignments, (len(shifts_sorted) == len(group_list)), work


def _struct_image_numbered(work, nucleus, size=(300, 260)):
    """Imagen PNG (array) de la estructura con los grupos numerados.

    Para 13C, los números se dibujan sobre los carbonos equivalentes.
    Para 1H, los hidrógenos explícitos se conservan y los números se dibujan
    sobre los H correspondientes, igual que una asignación de protones.
    """
    group_list = _equiv_groups(work, nucleus)
    label_of = defaultdict(list)

    for lbl, idxs in enumerate(group_list, start=1):
        for i in idxs:
            atom = work.GetAtomWithIdx(i)
            if nucleus == '1H':
                if atom.GetSymbol() != 'H':
                    continue
                tgt = i
            else:
                tgt = i
            if str(lbl) not in label_of[tgt]:
                label_of[tgt].append(str(lbl))

    m2 = Chem.Mol(work)
    for a in m2.GetAtoms():
        if a.GetIdx() in label_of:
            a.SetProp('atomNote', ','.join(label_of[a.GetIdx()]))

    # En 1H NO se remueven los H: la etiqueta debe estar en el protón,
    # no proyectada sobre el carbono portador.
    d = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    opts = d.drawOptions()
    opts.addAtomIndices = False
    opts.addStereoAnnotation = False
    rdMolDraw2D.PrepareAndDrawMolecule(d, m2)
    d.FinishDrawing()
    return mpimg.imread(io.BytesIO(d.GetDrawingText()), format='png')


def _resolve(smiles, shifts, nucleus):
    """Asignación + fallback común a todas las funciones de ploteo."""
    asg, clean, work = assign_groups(smiles, shifts, nucleus)
    if not asg:
        asg = [(sh, [], i + 1) for i, sh in enumerate(sorted(shifts, reverse=True))]
        clean, work = None, Chem.MolFromSmiles(smiles)
    return asg, clean, work


# ----------------------------------------------------------------------------- reporte en texto
def _fmt_value(v, empty='—'):
    try:
        if v is None:
            return empty
        if hasattr(v, '__len__') and not isinstance(v, str) and len(v) == 0:
            return empty
        if isinstance(v, float) and np.isnan(v):
            return empty
    except Exception:
        pass
    return str(v)


def _safe_col(row, col, empty='—'):
    try:
        return _fmt_value(row[col], empty=empty) if col in row.index else empty
    except Exception:
        return empty


def _format_peak_table(row):
    spec = row.get('spec_norm') if hasattr(row, 'get') else row['spec_norm']
    if not _has_peaks(spec):
        return '    Sin picos normalizados en spec_norm.'

    shifts = _shifts(spec)
    integ = {round(sh, 2): ig for sh, ig in spec}
    nucleus = _nuc_key(row['NMR_type'])
    asg, clean, work = _resolve(row['SMILES'], shifts, nucleus)

    lines = []

    if nucleus == '1H':
        lines.append('    Pico  ppm        Int.     Asignación        Lectura química')
        lines.append('    ----  ---------  -------  ----------------  ------------------------------')
    else:
        lines.append('    Pico  ppm        Int.     Asignación        Lectura química')
        lines.append('    ----  ---------  -------  ----------------  ------------------------------')

    for i, (sh, idxs, lbl) in enumerate(asg, start=1):
        ig = integ.get(round(sh, 2))
        ig_txt = '—' if ig is None else str(ig)
        assign_txt = f'grupo {lbl}' if lbl is not None else 'sin asignación'

        if nucleus == '1H':
            if ig is None:
                chem_txt = 'señal de protón; integración no informada'
            elif float(ig) == 1:
                chem_txt = '1 protón'
            else:
                chem_txt = f'{ig} protones equivalentes o solapados'
        elif nucleus == '13C':
            chem_txt = 'carbono observado por 13C NMR'
        else:
            chem_txt = f'señal observada por {nucleus}'

        lines.append(f'    {i:>4}  {sh:>9.2f}  {ig_txt:>7}  {assign_txt:<16}  {chem_txt}')

    extra = []

    if nucleus == '1H':
        total_h = 0
        for _, ig in spec:
            try:
                if ig is not None:
                    total_h += float(ig)
            except Exception:
                pass

        formula_h = _safe_col(row, 'n_h_mol')
        if formula_h != '—':
            extra.append(f'suma de integraciones = {total_h:g}H; fórmula = {formula_h}H')

    if clean is False:
        extra.append('la asignación es tentativa porque el número de señales no coincide con el número de grupos calculados')

    if clean is None or nucleus not in ('13C', '1H'):
        extra.append('la asignación átomo-señal no se aplica automáticamente para este núcleo')

    if extra:
        lines.append('    Nota: ' + '; '.join(extra) + '.')

    return '\n'.join(lines)


def describe_nmr_record(row, record_no=None):
    title = f'Registro {record_no}' if record_no is not None else 'Registro NMR'
    formula = _safe_col(row, 'formula')
    if formula == '—':
        formula = _smiles_to_formula(row['SMILES']) or '—'

    nucleus = _safe_col(row, "NMR_type")
    solvent = _safe_col(row, "NMR_solvent")
    frequency = _safe_col(row, "NMR_frequency")

    spec = row.get('spec_norm') if hasattr(row, 'get') else row['spec_norm']
    n_signals = len(spec) if _has_peaks(spec) else 0

    lines = [title]
    lines.append('-' * len(title))
    lines.append(f'Fórmula:        {formula}')
    lines.append(f'SMILES:         {_safe_col(row, "SMILES")}')
    lines.append(f'ID usado:       {_safe_col(row, "inchikey")}')
    lines.append(f'Núcleo:         {nucleus}')
    lines.append(f'Solvente:       {solvent}')
    lines.append(f'Frecuencia:     {frequency}')
    lines.append(f'Nº de señales:  {n_signals}')

    if 'n_h_mol' in row.index or 'n_h_signals' in row.index or 'h_match' in row.index:
        lines.append(f'H fórmula:      {_safe_col(row, "n_h_mol")}')
        lines.append(f'H integrados:   {_safe_col(row, "n_h_signals")}')
        lines.append(f'Coincide H:     {_safe_col(row, "h_match")}')

    if _has_peaks(spec):
        shifts = [p[0] for p in spec]
        lines.append(f'Rango ppm:      {min(shifts):.2f} – {max(shifts):.2f}')

        if str(nucleus).startswith('1H'):
            ints = []
            for _, ig in spec:
                try:
                    if ig is not None:
                        ints.append(float(ig))
                except Exception:
                    pass
            if ints:
                lines.append(f'Integración:    suma {sum(ints):g}H; señales con integración {len(ints)}')

        if str(nucleus).startswith('13C'):
            lines.append('Integración:    no aplica normalmente en 13C NMR desacoplado')

    if 'NMR_processed' in row.index:
        raw = _safe_col(row, 'NMR_processed')
        if len(raw) > 900:
            raw = raw[:900] + ' ...'
        lines.append(f'Procesado:      {raw}')

    lines.append('')
    lines.append('Picos / asignación')
    lines.append(_format_peak_table(row))

    return '\n'.join(lines)


def print_nmr_report(sub, max_records=None):
    if sub is None or len(sub) == 0:
        print('Sin registros para reportar.')
        return

    n = len(sub) if max_records is None else min(len(sub), max_records)

    print('\n' + '=' * 78)
    print('REPORTE NMR')
    print('=' * 78)

    summary_cols = [c for c in ['formula', 'SMILES', 'inchikey'] if c in sub.columns]

    if summary_cols:
        mols = sub[summary_cols].drop_duplicates().head(10)
        print('Moléculas encontradas:')
        for _, r in mols.iterrows():
            formula = r['formula'] if 'formula' in r.index else (_smiles_to_formula(r.get('SMILES')) or '—')
            print(f'  - {formula} | SMILES: {r.get("SMILES", "—")} | ID: {r.get("inchikey", "—")}')

        if 'inchikey' in sub.columns and sub["inchikey"].nunique() > len(mols):
            print(f'  ... {sub["inchikey"].nunique() - len(mols)} moléculas más')

    solvents = sorted(str(x) for x in sub['NMR_solvent'].dropna().unique()) if 'NMR_solvent' in sub.columns else []
    freqs = sorted(str(x) for x in sub['NMR_frequency'].dropna().unique()) if 'NMR_frequency' in sub.columns else []
    nucs = sorted(str(x) for x in sub['NMR_type'].dropna().unique()) if 'NMR_type' in sub.columns else []

    print(f'Solventes:       {", ".join(solvents) if solvents else "—"}')
    print(f'Frecuencias:     {", ".join(freqs) if freqs else "—"}')
    print(f'Núcleos:         {", ".join(nucs) if nucs else "—"}')
    print(f'Registros:       {len(sub)}')
    print(f'Registros vistos:{n}')

    for i, (_, row) in enumerate(sub.head(n).iterrows(), start=1):
        print('\n' + describe_nmr_record(row, i))

    if n < len(sub):
        print(f'\n(Se omiten {len(sub)-n} registros en el reporte; subí max_report_records.)')

# ----------------------------------------------------------------------------- consultas
def build_formula_index(df, smiles_col='SMILES', inchikey_col='inchikey', formula_col='formula'):
    if formula_col in df.columns:
        pairs = df[[formula_col, inchikey_col]].dropna().drop_duplicates(subset=[inchikey_col])
        return pairs.groupby(formula_col)[inchikey_col].apply(list).to_dict()
    pairs = df[[smiles_col, inchikey_col]].drop_duplicates(subset=[inchikey_col]).dropna()
    pairs['formula'] = pairs[smiles_col].apply(_smiles_to_formula)
    return pairs.dropna(subset=['formula']).groupby('formula')[inchikey_col].apply(list).to_dict()


def list_formula(data, formula, formula_index):
    """Lista las moléculas de una fórmula con su índice, SMILES y núcleos."""
    iks = formula_index.get(formula, [])
    if not iks:
        print(f'Sin moléculas con fórmula {formula}.'); return []
    print(f'Fórmula {formula} → {len(iks)} moléculas:\n')
    for i, k in enumerate(iks):
        sub = data[data['inchikey'] == k]
        sm = sub['SMILES'].iloc[0] if len(sub) else '?'
        nucs = sorted(sub['NMR_type'].dropna().unique())
        print(f'[{i}] {sm}\n     registros: {len(sub)} | núcleos: {nucs}\n')
    return iks


def query_nmr(data, smiles=None, inchikey=None, formula=None, formula_index=None,
              index=None, solvent=None, nmr_type=None, frequency=None,
              plot=False, max_plots=3, report=True, max_report_records=None,
              **plot_kwargs):
    """Filtra registros, imprime un reporte NMR y opcionalmente grafica.

    report=True muestra fórmula, SMILES/InChIKey, solventes, frecuencias, núcleo,
    picos ppm, integraciones y asignación tentativa átomo/grupo→pico.
    max_report_records limita cuántos registros se imprimen en texto.
    """
    if inchikey is not None:
        # Mantiene compatibilidad con la columna inchikey, pero también acepta SMILES/canónico
        # porque en algunos notebooks se usa este argumento con un SMILES.
        iks = [inchikey]
    elif formula is not None:
        if formula_index is None:
            print('Pasá formula_index'); return
        all_iks = formula_index.get(formula, [])
        if not all_iks:
            print(f'Sin moléculas con fórmula {formula}.'); return
        if index is not None:
            if index < 0 or index >= len(all_iks):
                print(f'index fuera de rango: hay {len(all_iks)} (0 a {len(all_iks)-1}).'); return
            iks = [all_iks[index]]
            print(f'Fórmula {formula} [{index}] → '
                  f'{data.loc[data["inchikey"] == iks[0], "SMILES"].iloc[0]}')
        else:
            iks = all_iks
            print(f'Fórmula {formula} → {len(iks)} moléculas. '
                  f'(index=N para una; list_formula() para verlas.)')
    elif smiles is not None:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            print(f'SMILES inválido: {smiles}'); return
        iks = [Chem.MolToSmiles(m)]
    else:
        raise ValueError('Pasá smiles, inchikey o formula')

    sub = data[data['inchikey'].isin(iks)].copy()
    if sub.empty and inchikey is not None and 'SMILES' in data.columns:
        m = Chem.MolFromSmiles(inchikey)
        if m is not None:
            canon = Chem.MolToSmiles(m)
            sub = data[(data['SMILES'] == inchikey) | (data['SMILES'] == canon)].copy()
    if sub.empty:
        print('Sin registros'); return
    if solvent:
        sub = sub[sub['NMR_solvent'].str.lower() == solvent.lower()]
    if nmr_type:
        sub = sub[sub['NMR_type'].str.lower() == nmr_type.lower()]
    if frequency:
        sub = sub[sub['NMR_frequency'] == frequency]
    if sub.empty:
        print('Sin registros con esos filtros'); return

    print(f'Moléculas: {sub["inchikey"].nunique()} | Registros: {len(sub)}')
    print(f'Núcleos: {sorted(sub["NMR_type"].dropna().unique())}')

    if report:
        print_nmr_report(sub, max_records=max_report_records)

    if plot:
        sub_p = sub[sub['spec_norm'].apply(_has_peaks)]
        for k, (_, row) in enumerate(sub_p.iterrows()):
            if k >= max_plots:
                print(f'(Se omiten {len(sub_p)-max_plots}; subí max_plots)'); break
            plot_assigned_spectrum(row, **plot_kwargs)
    return sub


# ----------------------------------------------------------------------------- ploteo
def plot_assigned_spectrum(row, ppm_range=None, n_points=6000, linewidth_ppm=None,
                           figsize=(12.5, 5.2), struct_size=(620, 430)):
    """Estructura numerada + espectro simulado con cada pico etiquetado por su grupo."""
    spec = row['spec_norm']
    if not _has_peaks(spec):
        print('Sin picos para graficar.'); return
    shifts = _shifts(spec)
    integ = {round(sh, 2): ig for sh, ig in spec}
    nucleus = _nuc_key(row['NMR_type'])

    (dmin, dmax), dlw = _NUC_DEFAULTS.get(nucleus, ((min(shifts)-10, max(shifts)+10), 0.5))
    pmin, pmax = ppm_range if ppm_range else (dmin, dmax)
    hw = linewidth_ppm if linewidth_ppm is not None else dlw

    asg, clean, work = _resolve(row['SMILES'], shifts, nucleus)

    fig = plt.figure(figsize=figsize, dpi=110)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 3.0], wspace=0.06)
    axS = fig.add_subplot(gs[0]); ax = fig.add_subplot(gs[1])
    if work is not None:
        try:
            axS.imshow(_struct_image_numbered(work, nucleus, struct_size))
        except Exception:
            axS.text(0.5, 0.5, '(estructura n/d)', ha='center')
    axS.axis('off')
    axS.set_title(_smiles_to_formula(row['SMILES']) or '', fontsize=11, fontweight='bold')

    x = np.linspace(pmin, pmax, n_points); y = np.zeros_like(x)
    for sh, _, _ in asg:
        y += _lorentz(x, sh, hw)
    ax.plot(x, y, 'k', lw=0.9); ax.invert_xaxis()
    ax.set_yticks([]); ax.set_xlabel('ppm')
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    for sh, idxs, lbl in asg:
        if lbl is not None:
            ax.annotate(str(lbl), (sh, _lorentz(sh, sh, hw)), xytext=(0, 9),
                        textcoords='offset points', ha='center',
                        fontsize=11, fontweight='bold', color='crimson')
        ig = integ.get(round(sh, 2))
        ax.annotate(f'{sh:.2f}' + (f'\n{ig}H' if ig is not None else ''), (sh, 0),
                    xytext=(0, -16), textcoords='offset points',
                    ha='center', fontsize=7, color='dimgray')

    tag = '   (! orden tentativo: nº grupos ≠ nº picos)' if clean is False else \
          ('   (asignación no aplicada a este núcleo)' if nucleus not in ('13C', '1H') else '')
    ax.set_title(f'{row["NMR_type"]} | {row["NMR_solvent"]} | {row["NMR_frequency"]} | '
                 f'{len(shifts)} picos{tag}', fontsize=9)
    plt.show()
    plt.close(fig)


def plot_assigned_vertical(row, ppm_range=None, n_points=6000, linewidth_ppm=None,
                           figsize=(11, 8), struct_size=(560, 360)):
    """Estructura GRANDE arriba, espectro abajo. Mejor para moléculas grandes,
    donde el layout lado-a-lado deja la estructura demasiado chica."""
    spec = row['spec_norm']
    if not _has_peaks(spec):
        print('Sin picos para graficar.'); return
    shifts = _shifts(spec)
    integ = {round(sh, 2): ig for sh, ig in spec}
    nucleus = _nuc_key(row['NMR_type'])

    (dmin, dmax), dlw = _NUC_DEFAULTS.get(nucleus, ((min(shifts)-10, max(shifts)+10), 0.5))
    pmin, pmax = ppm_range if ppm_range else (dmin, dmax)
    hw = linewidth_ppm if linewidth_ppm is not None else dlw

    asg, clean, work = _resolve(row['SMILES'], shifts, nucleus)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.4, 1], hspace=0.15)
    axS = fig.add_subplot(gs[0]); ax = fig.add_subplot(gs[1])
    if work is not None:
        try:
            axS.imshow(_struct_image_numbered(work, nucleus, struct_size))
        except Exception:
            axS.text(0.5, 0.5, '(estructura n/d)', ha='center')
    axS.axis('off')
    axS.set_title(_smiles_to_formula(row['SMILES']) or '', fontsize=11)

    x = np.linspace(pmin, pmax, n_points); y = np.zeros_like(x)
    for sh, _, _ in asg:
        y += _lorentz(x, sh, hw)
    ax.plot(x, y, 'k', lw=0.9); ax.invert_xaxis()
    ax.set_yticks([]); ax.set_xlabel('ppm')
    for sp in ('top', 'right', 'left'):
        ax.spines[sp].set_visible(False)
    for sh, idxs, lbl in asg:
        if lbl is not None:
            ax.annotate(str(lbl), (sh, _lorentz(sh, sh, hw)), xytext=(0, 9),
                        textcoords='offset points', ha='center',
                        fontsize=10, fontweight='bold', color='crimson')
        ig = integ.get(round(sh, 2))
        ax.annotate(f'{sh:.2f}' + (f'\n{ig}H' if ig is not None else ''), (sh, 0),
                    xytext=(0, -16), textcoords='offset points',
                    ha='center', fontsize=7, color='dimgray')

    tag = '   (! orden tentativo: nº grupos ≠ nº picos)' if clean is False else \
          ('   (asignación no aplicada a este núcleo)' if nucleus not in ('13C', '1H') else '')
    ax.set_title(f'{row["NMR_type"]} | {row["NMR_solvent"]} | {row["NMR_frequency"]} | '
                 f'{len(shifts)} picos{tag}', fontsize=9)
    plt.show()
    plt.close(fig)


def plot_assignment_table(row, figsize=(8, 4), struct_size=(320, 300)):
    """Tabla ppm | (Int.) | Asign. + estructura numerada. Sin simular picos (ideal 13C)."""
    spec = row['spec_norm']
    if not _has_peaks(spec):
        print('Sin picos para mostrar.'); return
    shifts = _shifts(spec)
    integ = {round(sh, 2): ig for sh, ig in spec}
    nucleus = _nuc_key(row['NMR_type'])
    asg, clean, work = _resolve(row['SMILES'], shifts, nucleus)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.1], wspace=0.05)
    axT = fig.add_subplot(gs[0]); axS = fig.add_subplot(gs[1])

    axT.axis('off')
    has_int = any(integ.get(round(sh, 2)) is not None for sh, _, _ in asg)
    headers = ['ppm', 'Int.', 'Asign.'] if has_int else ['ppm', 'Asign.']
    xcols = [0.05, 0.45, 0.78] if has_int else [0.15, 0.6]
    y0 = 0.92; dy = 0.9 / (len(asg) + 1)
    for x, h in zip(xcols, headers):
        axT.text(x, y0, h, fontsize=11, fontweight='bold', transform=axT.transAxes)
    for r, (sh, idxs, lbl) in enumerate(asg, start=1):
        ig = integ.get(round(sh, 2))
        vals = [f'{sh:.2f}', (f'{ig}' if ig is not None else '—'), str(lbl)] if has_int \
               else [f'{sh:.2f}', str(lbl)]
        for x, val in zip(xcols, vals):
            axT.text(x, y0 - r*dy, val, fontsize=10, transform=axT.transAxes, family='monospace')

    if work is not None:
        try:
            axS.imshow(_struct_image_numbered(work, nucleus, struct_size))
        except Exception:
            axS.text(0.5, 0.5, '(estructura n/d)', ha='center')
    axS.axis('off')

    tag = ' (! orden tentativo)' if clean is False else ''
    fig.suptitle(f'{row["NMR_type"]} | {row["NMR_solvent"]} | {row["NMR_frequency"]} | '
                 f'{_smiles_to_formula(row["SMILES"])}{tag}', fontsize=10)
    plt.tight_layout()
    plt.show()
    plt.close(fig)
    plt.close(fig)


def plot_formula_grid(data, formula, formula_index, n_cols=2, max_mols=12,
                      nmr_type='1H NMR', per_size=(7.5, 3.2)):
    """Grilla de moléculas de una fórmula (n_cols por fila), con índice [i] en cada título."""
    iks = formula_index.get(formula, [])
    if not iks:
        print(f'Sin moléculas con fórmula {formula}.'); return

    chosen = []
    for i, k in enumerate(iks):
        sub = data[(data['inchikey'] == k) & (data['spec_norm'].apply(_has_peaks))]
        if nmr_type:
            pref = sub[sub['NMR_type'].str.lower() == nmr_type.lower()]
            sub = pref if len(pref) else sub
        if len(sub):
            chosen.append((i, sub.iloc[0]))
        if len(chosen) >= max_mols:
            break
    if not chosen:
        print('Ninguna molécula con espectro para graficar.'); return

    n = len(chosen); n_rows = (n + n_cols - 1) // n_cols
    fig = plt.figure(figsize=(per_size[0]*n_cols, per_size[1]*n_rows))
    outer = fig.add_gridspec(n_rows, n_cols, hspace=0.45, wspace=0.2)

    for cell, (idx, row) in enumerate(chosen):
        r, c = divmod(cell, n_cols)
        inner = outer[r, c].subgridspec(1, 2, width_ratios=[1, 3], wspace=0.05)
        axS = fig.add_subplot(inner[0]); ax = fig.add_subplot(inner[1])

        shifts = _shifts(row['spec_norm'])
        nucleus = _nuc_key(row['NMR_type'])
        (pmin, pmax), hw = _NUC_DEFAULTS.get(nucleus, ((min(shifts)-10, max(shifts)+10), 0.5))
        asg, clean, work = _resolve(row['SMILES'], shifts, nucleus)

        if work is not None:
            try:
                axS.imshow(_struct_image_numbered(work, nucleus, (260, 220)))
            except Exception:
                axS.text(0.5, 0.5, '(n/d)', ha='center')
        axS.axis('off')

        x = np.linspace(pmin, pmax, 3000); y = np.zeros_like(x)
        for sh, _, _ in asg:
            y += _lorentz(x, sh, hw)
        ax.plot(x, y, 'k', lw=0.8); ax.invert_xaxis()
        ax.set_yticks([]); ax.tick_params(labelsize=7)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        for sh, idxs, lbl in asg:
            if lbl is not None:
                ax.annotate(str(lbl), (sh, _lorentz(sh, sh, hw)), xytext=(0, 5),
                            textcoords='offset points', ha='center',
                            fontsize=8, fontweight='bold', color='crimson')

        tag = ' (! tentativo)' if clean is False else ''
        axS.set_title(f'[{idx}]  {_smiles_to_formula(row["SMILES"]) or ""}',
                      fontsize=9, fontweight='bold')
        ax.set_title(f'{row["NMR_type"]} | {row["NMR_frequency"]}{tag}', fontsize=7)

    plt.suptitle(f'Fórmula {formula} — {n} moléculas (índice entre corchetes)',
                 fontsize=11, y=1.0)
    plt.tight_layout()
    plt.show()
    plt.close(fig)
