"""Helpers para procesamiento paralelo de SMILES con RDKit.
Poné este archivo en la MISMA carpeta que el notebook.
Definir la función en un módulo (no en el notebook) evita el PicklingError
de loky en Windows: loky la serializa por su path de módulo."""

def smi_properties(smi):
    """(canon_smiles, formula, n_h) para un SMILES. (None, None, None) si inválido."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    if not isinstance(smi, str):
        return (None, None, None)
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return (None, None, None)
    canon = Chem.MolToSmiles(m)
    formula = CalcMolFormula(m)
    n_h = sum(a.GetTotalNumHs() + (a.GetSymbol() == 'H') for a in m.GetAtoms())
    return (canon, formula, n_h)


def _parse_integration(integration, default=None):
    """'2H' -> 2, '0.96H' -> 0.96. `default` si no parsea."""
    if integration is None:
        return default
    txt = str(integration).strip().rstrip('Hh').strip()
    try:
        val = float(txt)
        return int(val) if val.is_integer() else val
    except ValueError:
        digits = ''.join(c for c in str(integration) if c.isdigit() or c == '.')
        try:
            val = float(digits)
            return int(val) if val.is_integer() else val
        except ValueError:
            return default


def parse_spec(s):
    """Parsea un string de NMR_processed a tupla ((shift, integracion), ...) ordenada."""
    import ast
    if not isinstance(s, str):
        return None
    try:
        parsed = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return None
    peaks = []
    for t in parsed:
        if not t:
            continue
        if isinstance(t[0], (int, float)):
            peaks.append((float(t[0]), None))
        elif isinstance(t[0], str) and len(t) >= 5:
            try:
                shift = (float(t[3]) + float(t[4])) / 2.0
            except (ValueError, TypeError, IndexError):
                continue
            integ = _parse_integration(t[2]) if len(t) >= 3 else None
            peaks.append((shift, integ))
    if not peaks:
        return None
    peaks.sort(key=lambda p: p[0])
    return tuple((round(sh, 2), ig) for sh, ig in peaks)
