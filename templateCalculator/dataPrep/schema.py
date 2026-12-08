############################################################################################
"""
Input form definition for the UI (served at GET /schema).

Defaults come straight from the data check defaults so there's one source of truth.
Field types:
    number, integer, boolean, string, select     sent as params
    list_number, list_string                     sent as tables
show_if hides a field unless another field has one of the listed values.
Add a field here and it shows up in ML-Platform-UI with no UI changes.
"""
############################################################################################
try:
    from dataPrep.dataChecks import SYNTHETIC_DEFAULTS as D, TARGET_FUNCTIONS
except ImportError:
    from .dataChecks import SYNTHETIC_DEFAULTS as D, TARGET_FUNCTIONS

############################################################################################
def field(name='', label='', type='number', default=None, help='', options=None, min=None, max=None, show_if=None):
    f = {'name': name, 'label': label or name, 'type': type, 'default': default,
         'kind': 'table' if type.startswith('list_') else 'param'}
    if help: f['help'] = help
    if options is not None: f['options'] = options
    if min is not None: f['min'] = min
    if max is not None: f['max'] = max
    if show_if: f['show_if'] = show_if
    return f

############################################################################################
def getSchema():
    synthetic = {'dataset_mode': ['synthetic']}
    return {
        'name': 'template',
        'title': 'Template Calculator',
        'description': 'Starting point for a new calculator: synthetic tabular data, data checks and a linear regression baseline.',
        'groups': [
            {'name': 'Run', 'fields': [
                field('name', 'Run name', 'string', 'Template_Results'),
                field('problemType', 'Problem type', 'select', 'PROB01', options=['PROB01', 'PROB02', 'PROB03', 'PROB04'],
                      help='PROB01 is the example baseline, the rest are placeholders'),
                field('dataset_mode', 'Dataset', 'select', 'synthetic', options=['synthetic', 'existing']),
                field('csv_path', 'CSV path', 'string', '', show_if={'dataset_mode': ['existing']}, help='Relative to the repo'),
                field('target_column', 'Target column', 'string', 'target'),
            ]},
            {'name': 'Synthetic Data', 'fields': [
                field('random_seed', 'Random seed', 'integer', D['random_seed'], show_if=synthetic),
                field('n_rows', 'Rows', 'integer', D['n_rows'], min=20, show_if=synthetic),
                field('n_features', 'Features', 'integer', D['n_features'], min=1, show_if=synthetic),
                field('n_informative', 'Informative features', 'integer', D['n_informative'], min=1, show_if=synthetic),
                field('target_function', 'Target function', 'select', D['target_function'], options=TARGET_FUNCTIONS, show_if=synthetic),
                field('noise_std', 'Noise (fraction of target std)', 'number', D['noise_std'], min=0, show_if=synthetic),
                field('missing_fraction', 'Missing values (fraction)', 'number', D['missing_fraction'], min=0, max=0.5, show_if=synthetic),
            ]},
            {'name': 'Model', 'fields': [
                field('test_size', 'Test fraction', 'number', 0.3, min=0.05, max=0.5),
                field('split_seed', 'Split seed', 'integer', 0),
            ]},
        ],
    }
############################################################################################
