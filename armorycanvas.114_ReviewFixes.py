# Armory Canvas Editor script
import bpy
import gpu
import blf
import json
import os
import math
import re
from functools import lru_cache
from contextlib import contextmanager
from types import SimpleNamespace
from time import perf_counter
from mathutils import Matrix, Vector
from gpu_extras.batch import batch_for_shader
from bpy.app.handlers import persistent
from bpy.types import NodeTree, Node, NodeSocket, Operator, Panel, UIList, Menu, PropertyGroup
from bpy.props import (
    IntVectorProperty, BoolVectorProperty,
    StringProperty, IntProperty, FloatProperty,
    FloatVectorProperty, EnumProperty, BoolProperty, PointerProperty, CollectionProperty
)
from bpy_extras.io_utils import ImportHelper, ExportHelper

_canvas_draw_cache = None

def _unregister_previous_canvas_editor():
    # The persistent save handler identifies the previous script run, even
    # when Blender executed it in a different Text Editor namespace.
    for callback in tuple(bpy.app.handlers.save_pre):
        previous = getattr(callback, '__globals__', {})
        if (callback is previous.get('on_blend_save_pre')
                and previous.get('draw_armory_canvas_callback')
                and previous.get('TYPE_TO_NODE_BL_IDNAME')
                and previous.get('unregister')):
            previous['unregister']()
            break


_unregister_previous_canvas_editor()

_draw_handler = None
_UPDATING_PARENT_UI = False

# Supported extensions for automatic asset type detection
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.tga', '.bmp'}
FONT_EXTENSIONS = {'.ttf', '.otf', '.woff', '.woff2', '.ttc'}
ALL_ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | FONT_EXTENSIONS

def resolve_asset_type(filepath: str) -> str:
    """Infers whether the unified asset path points to an image or font."""
    if not filepath:
        return 'NONE'
    ext = os.path.splitext(bpy.path.abspath(filepath))[1].lower()
    if ext in IMAGE_EXTENSIONS:
        return 'IMAGE'
    if ext in FONT_EXTENSIONS:
        return 'FONT'
    return 'NONE'

DEFAULT_LIGHT_THEME = [{
    "NAME": "Default Light",
    "WINDOW_BG_COL": -1052689,
    "WINDOW_TINT_COL": -14540254,
    "ACCENT_COL": -1118482,
    "ACCENT_HOVER_COL": -4473925,
    "ACCENT_SELECT_COL": -5592406,
    "BUTTON_COL": -3355444,
    "BUTTON_TEXT_COL": -14540254,
    "BUTTON_HOVER_COL": -5000269,
    "BUTTON_PRESSED_COL": -5131855,
    "TEXT_COL": -6710887,
    "LABEL_COL": -5592406,
    "SEPARATOR_COL": -6710887,
    "HIGHLIGHT_COL": -14656100,
    "CONTEXT_COL": -5592406,
    "DISABLED_COL": -5592406,
    "DISABLED_TEXT_COL": -5592406,
    "PANEL_BG_COL": -5592406,
    "FONT_SIZE": 26,
    "ELEMENT_W": 200,
    "ELEMENT_H": 48,
    "ELEMENT_OFFSET": 8,
    "ARROW_SIZE": 10,
    "BUTTON_H": 44,
    "CHECK_SIZE": 30,
    "CHECK_SELECT_SIZE": 16,
    "SCROLL_W": 12,
    "TEXT_OFFSET": 16,
    "TAB_W": 24,
    "FILL_WINDOW_BG": False,
    "FILL_BUTTON_BG": True,
    "FILL_ACCENT_BG": False,
    "LINK_STYLE": 0,
    "FULL_TABS": False
}]

# Zui theme editor. Theme data remains in Armory's _themes.json schema.
_THEME_EDITING = False
THEME_COLOR_KEYS = ('TEXT_COL', 'BUTTON_COL', 'BUTTON_TEXT_COL', 'BUTTON_HOVER_COL', 'BUTTON_PRESSED_COL', 'CONTEXT_COL', 'DISABLED_COL', 'DISABLED_TEXT_COL',
                    'ACCENT_COL', 'ACCENT_HOVER_COL', 'ACCENT_SELECT_COL', 'PANEL_BG_COL',
                    'WINDOW_BG_COL', 'LABEL_COL', 'SEPARATOR_COL', 'HIGHLIGHT_COL')

def canvas_theme_list(tree):
    return [dict(theme) for theme in decode_canvas_theme_list(tree.theme_json)]


@lru_cache(maxsize=16)
def decode_canvas_theme_list(source):
    try:
        data = json.loads(source)
        if isinstance(data, list):
            themes = [x for x in data if isinstance(x, dict)]
            if themes:
                return themes
    except (TypeError, ValueError):
        pass
    return [dict(DEFAULT_LIGHT_THEME[0])]

def canvas_current_theme(tree):
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == tree and 'theme' in cache:
        return cache['theme']
    themes = canvas_theme_list(tree)
    return next((t for t in themes if t.get('NAME') == tree.theme_name), themes[0])

def canvas_theme_text_offset(tree):
    return max(0, min(256, int(canvas_current_theme(tree).get('TEXT_OFFSET', 16))))

def canvas_text_padding(node):
    padding = node.text_offset if node.use_local_padding else canvas_theme_text_offset(node.id_data)
    return canvas_layer_pixels(node, padding)


def normalize_text_lines(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def canvas_element_text(node):
    if node.text_source and (node.armory_type == '20' or
                             (node.armory_type == '0' and (node.multiline or node.wrap_text))):
        return normalize_text_lines(node.text_source.as_string())
    return node.text_content


def decode_canvas_multiline(value):
    return re.sub(r"\\(- |\\)|- ", lambda match: match[1] or "\n", normalize_text_lines(value))


def encode_canvas_multiline(text):
    return normalize_text_lines(text).replace("\\", "\\\\").replace("- ", r"\- ").replace("\n", "- ")


def get_multiline_text(node):
    return encode_canvas_multiline(node.text_content)


def set_multiline_text(node, value):
    node.text_content = decode_canvas_multiline(value)


def canvas_node_font_size(node, tree):
    if node.font_mode == 'FIXED':
        return max(1, canvas_layer_pixels(node, node.font_size))
    if node.font_mode == 'HEIGHT':
        return max(4, min(256, math.floor((canvas_window_title_height(node) if canvas_has_window_title(node) else node.height) * 0.72 + 0.5)))
    return max(1, canvas_layer_pixels(node, canvas_theme_font_size(tree)))

def get_font_mode(node):
    stored = node.get("font_mode")
    if stored in (0, 1, 2):
        return stored
    # Match the earlier preview for existing nodes and new Text elements.
    if node.armory_type == '0':
        return 2
    return 1 if node.preview_font_override else 0

def set_font_mode(node, value):
    node["font_mode"] = value
    mark_tree_dirty(node, None)

def canvas_theme_font_size(tree):
    return max(4, min(256, int(canvas_current_theme(tree).get('FONT_SIZE', 26))))

def canvas_button_variant_value(node, key):
    if node.armory_type != '2' or node.control_variant == 'STEPPER' or not node.button_theme_variant:
        return None
    themes = decode_canvas_theme_list(node.id_data.theme_json)
    variant = next((theme for theme in themes if theme.get('NAME') == node.button_theme_variant), {})
    value = variant.get(key)
    return value if type(value) is int else None


def canvas_button_theme_color(node, key):
    value = canvas_button_variant_value(node, key)
    return canvas_theme_color(node.id_data, key) if value is None else argb_int_to_rgba(value)


def canvas_theme_color(tree, key):
    value = canvas_current_theme(tree).get(key)
    if not isinstance(value, int):
        if key == 'DISABLED_COL':
            return canvas_theme_color(tree, 'CONTEXT_COL')
        if key == 'DISABLED_TEXT_COL':
            return canvas_theme_color(tree, 'LABEL_COL')
        value = DEFAULT_LIGHT_THEME[0][key]
    return argb_int_to_rgba(value)


def draw_canvas_pair(layout, node, prop, label, axes, *, first_index=0):
    if label:
        layout.label(text=label)
    row = layout.row(align=True)
    for index, axis in enumerate(axes, first_index):
        row.prop(node, prop, index=index, text=axis)


def canvas_element_color(node, element_type):
    key = 'TEXT_COL' if element_type == 0 else 'BUTTON_COL' if element_type in {2, 12, 13, 14, 15, 16, 17, 18, 19} else 'ACCENT_COL'
    if element_type == 3:
        key = {'WINDOW': 'WINDOW_BG_COL', 'MODAL': 'WINDOW_BG_COL',
               'LIST': 'PANEL_BG_COL', 'SPLIT': 'SEPARATOR_COL'}.get(node.container_ui, key)
    elif element_type == 2 and (node.header_behavior == 'PANEL' or node.popup_menu):
        key = 'PANEL_BG_COL'
    color = (canvas_paint_color(node, "element_color") if node.use_element_color
             else canvas_button_theme_color(node, key) if element_type == 2
             else canvas_theme_color(node.id_data, key))
    session = _canvas_simulations.get(node.id_data.as_pointer())
    if element_type == 2 and node.control_variant != 'STEPPER' and session and not node.disabled:
        if session['pressed'] == node.name:
            color = canvas_paint_color(node, "color_press") if node.use_press_override else canvas_button_theme_color(node, 'BUTTON_PRESSED_COL')
        elif session['hover'] == node.name:
            color = canvas_paint_color(node, "color_hover") if node.use_hover_override else canvas_button_theme_color(node, 'BUTTON_HOVER_COL')
    return color


def canvas_has_window_title(node):
    return node.armory_type == '3' and node.container_ui in {'WINDOW', 'MODAL'} and not canvas_is_layer(node)


def canvas_has_top_bar(node):
    return canvas_has_window_title(node) or (
        node.armory_type == '2' and node.control_variant != 'STEPPER'
        and (node.header_behavior == 'PANEL' or node.popup_menu)
    )


def set_canvas_top_bar_height(node, height):
    if canvas_has_window_title(node):
        node['top_bar_height'] = height
    else:
        node.height = height


def canvas_title_text(node):
    return node.text_content if node.is_property_set('text_content') else node.element_name


def canvas_control_text_color(node, element_type):
    if element_type == 0:
        return canvas_element_color(node, element_type)
    if (element_type in TEXT_OVERRIDE_TYPES or canvas_has_window_title(node)) and node.use_text_override:
        color = canvas_paint_color(node, "color_text")
    else:
        color = (canvas_button_theme_color(node, 'BUTTON_TEXT_COL') if element_type == 2
                 else canvas_theme_color(node.id_data, 'TEXT_COL'))
    return color


def canvas_preview_label(node):
    kind = int(node.armory_type)
    if kind not in TEXT_CAPABLE_TYPES and not canvas_has_window_title(node):
        return ''
    text = canvas_element_text(node)
    if node.dialog_role in {'TITLE', 'MESSAGE'}:
        parent = get_parent_node(node)
        while parent is not None:
            payload = simulation_value(parent, 'dialog', None)
            if payload is not None:
                text = payload[0 if node.dialog_role == 'TITLE' else 1] or text
                break
            parent = get_parent_node(parent)
    label = text or node.element_name
    if kind in {10, 11, 20}:
        return simulation_value(node, "input", text if node.armory_type == '20' and node.text_source else node.preview_input_text or label)
    return 'A Aa' if kind == 0 and not text and label == 'Text' else label


CANVAS_THEME_FONTS = (
    ('theme_font_regular', 'FONT_PATH', 'Regular'),
    ('theme_font_bold', 'FONT_BOLD_PATH', 'Bold'),
    ('theme_font_italic', 'FONT_ITALIC_PATH', 'Italic'),
    ('theme_font_bold_italic', 'FONT_BOLD_ITALIC_PATH', 'Bold & Italic'),
)


def theme_load_fields(tree):
    global _THEME_EDITING
    theme = canvas_current_theme(tree)
    _THEME_EDITING = True
    try:
        tree.theme_edit_name = str(theme.get('NAME', 'Default Light'))
        tree.theme_font_size = canvas_theme_font_size(tree)
        for prop, key, _ in CANVAS_THEME_FONTS:
            font = bpy.data.fonts.get(theme.get(key + '_DATABLOCK', ''))
            path = theme.get(key)
            if font is None and isinstance(path, str) and path:
                path = bpy.path.abspath(path)
                font = next((item for item in bpy.data.fonts
                             if bpy.path.abspath(item.filepath) == path), None)
                if font is None and os.path.isfile(path):
                    try:
                        font = bpy.data.fonts.load(path, check_existing=True)
                    except RuntimeError:
                        pass
            if font is not None:
                canvas_pack_theme_font(font)
            setattr(tree, prop, font)
        tree.theme_text_offset = canvas_theme_text_offset(tree)
        for key in THEME_COLOR_KEYS:
            setattr(tree, 'theme_' + key.lower(), canvas_theme_color(tree, key))
    finally:
        _THEME_EDITING = False

def theme_field_update(self, context, changed_key=None):
    if _THEME_EDITING:
        return
    themes = canvas_theme_list(self)
    current = canvas_current_theme(self)
    for theme in themes:
        if theme.get('NAME') == current.get('NAME'):
            for key in ((changed_key,) if changed_key else THEME_COLOR_KEYS):
                theme[key] = rgba_to_argb_int(getattr(self, 'theme_' + key.lower()))
            break
    self.theme_json = json.dumps(themes, ensure_ascii=False)
    self.is_dirty = True

def canvas_pack_theme_font(font):
    if font.library is None and font.filepath != '<builtin>':
        font.use_fake_user = True
        if not font.packed_file and os.path.isfile(bpy.path.abspath(font.filepath)):
            try:
                font.pack()
            except RuntimeError:
                pass


def theme_font_update(prop, key):
    def update(tree, context):
        if _THEME_EDITING:
            return
        themes = canvas_theme_list(tree)
        selected = next((theme for theme in themes if theme.get('NAME') == tree.theme_name), themes[0])
        font = getattr(tree, prop)
        if font is None:
            selected.pop(key, None)
            selected.pop(key + '_DATABLOCK', None)
        else:
            canvas_pack_theme_font(font)
            selected[key] = font.filepath
            selected[key + '_DATABLOCK'] = font.name
        tree.theme_json = json.dumps(themes, ensure_ascii=False)
        mark_tree_dirty(tree, context)
    return update


def theme_font_size_update(self, context):
    if _THEME_EDITING:
        return
    themes = canvas_theme_list(self)
    for theme in themes:
        if theme.get('NAME') == self.theme_name:
            theme['FONT_SIZE'] = int(self.theme_font_size)
            break
    self.theme_json = json.dumps(themes, ensure_ascii=False)
    self.is_dirty = True

def theme_text_offset_update(self, context):
    if _THEME_EDITING:
        return
    themes = canvas_theme_list(self)
    for theme in themes:
        if theme.get('NAME') == self.theme_name:
            theme['TEXT_OFFSET'] = int(self.theme_text_offset)
            break
    self.theme_json = json.dumps(themes, ensure_ascii=False)
    self.is_dirty = True

def make_theme_color_update(key):
    def update(self, context):
        theme_field_update(self, context, key)
    return update

def canvas_theme_path(tree):
    if tree.export_filepath:
        return os.path.join(os.path.dirname(os.path.abspath(bpy.path.abspath(tree.export_filepath))), '_themes.json')
    return os.path.join(get_default_armory_asset_dir(), '_themes.json')

def theme_import_file(tree, path):
    if not os.path.isfile(path):
        return False
    with open(path, 'r', encoding='utf-8-sig') as handle:
        data = json.load(handle)
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ValueError('Expected an Armory _themes.json array')
    tree.theme_json = json.dumps(data, ensure_ascii=False)
    if not any(t.get('NAME') == tree.theme_name for t in data) and data:
        tree.theme_name = str(data[0].get('NAME', 'Default Light'))
    theme_load_fields(tree)
    return True

TYPE_TO_NODE_BL_IDNAME = {
    0:  'ArmoryCanvasTextNode',
    1:  'ArmoryCanvasImageNode',
    2:  'ArmoryCanvasButtonNode',
    3:  'ArmoryCanvasEmptyNode',
    10: 'ArmoryCanvasTextInputNode',
    20: 'ArmoryCanvasTextAreaNode',
    6:  'ArmoryCanvasCheckNode',
    7:  'ArmoryCanvasRadioNode',
    11: 'ArmoryCanvasKeyInputNode',
    8:  'ArmoryCanvasComboBoxNode',
    9:  'ArmoryCanvasSliderNode',
    12: 'ArmoryCanvasFilledRectNode',
    13: 'ArmoryCanvasRectNode',
    14: 'ArmoryCanvasFilledCircleNode',
    15: 'ArmoryCanvasCircleNode',
    16: 'ArmoryCanvasFilledTriangleNode',
    17: 'ArmoryCanvasTriangleNode',
    18: 'ArmoryCanvasProgressNode',
    19: 'ArmoryCanvasCProgressNode',
}

NODE_GROUP_DEFAULTS = {
    'BASIC':    (0.24, 0.34, 0.46),
    'BUTTONS':  (0.18, 0.42, 0.44),
    'INPUTS':   (0.46, 0.35, 0.18),
    'SHAPES':   (0.34, 0.25, 0.48),
    'PROGRESS': (0.18, 0.44, 0.28),
}

def linear_to_srgb_channel(c):
    c = max(0.0, min(1.0, float(c)))
    if c <= 0.0031308:
        return c * 12.92
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055

def srgb_to_linear_channel(c):
    c = max(0.0, min(1.0, float(c)))
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4

def rgba_to_argb_int(rgba):
    r = int(round(linear_to_srgb_channel(rgba[0]) * 255))
    g = int(round(linear_to_srgb_channel(rgba[1]) * 255))
    b = int(round(linear_to_srgb_channel(rgba[2]) * 255))
    a = int(round(max(0.0, min(1.0, float(rgba[3]))) * 255))
    val = (a << 24) | (r << 16) | (g << 8) | b
    return val - 0x100000000 if val >= 0x80000000 else val

def argb_int_to_rgba(argb_val):
    uval = int(argb_val) & 0xFFFFFFFF
    a = ((uval >> 24) & 0xFF) / 255.0
    r = srgb_to_linear_channel(((uval >> 16) & 0xFF) / 255.0)
    g = srgb_to_linear_channel(((uval >> 8) & 0xFF) / 255.0)
    b = srgb_to_linear_channel((uval & 0xFF) / 255.0)
    return (r, g, b, a)

class CanvasGradient(tuple):
    def __new__(cls, start, end, angle, kind='LINEAR', origin=(.5, .5), distance=0, scale=1, stops=(), interpolation='LINEAR'):
        color = super().__new__(cls, start)
        color.end = tuple(end)
        color.angle = angle
        color.kind = kind
        color.origin = tuple(origin)
        color.distance = distance
        color.scale = scale
        color.stops = tuple(stops)
        color.interpolation = interpolation
        return color

    def with_colors(self, start, end, convert=None):
        stops = self.stops if convert is None else tuple((position, convert(ink)) for position, ink in self.stops)
        return CanvasGradient(start, end, self.angle, self.kind, self.origin, self.distance,
                              self.scale, stops, self.interpolation)


_CANVAS_GRADIENT_EXTRA_STOPS = 6
_CANVAS_GRADIENT_INTERPOLATIONS = ('LINEAR', 'CONSTANT', 'SMOOTH', 'BSPLINE')


def canvas_gradient_stop_properties(slot, index):
    return f"{slot}_stop_{index}_position", f"{slot}_stop_{index}_color"


def canvas_gradient_extra_stops(owner, slot):
    for index in range(getattr(owner, slot + "_stop_count")):
        position, color = canvas_gradient_stop_properties(slot, index)
        yield getattr(owner, position), tuple(getattr(owner, color))



def canvas_paint_color(node, prop):
    start = getattr(node, prop)
    if canvas_draw_enabled("view_gradients") and getattr(node, prop + "_paint") == 'GRAD':
        return CanvasGradient(start, getattr(node, prop + "_end"), getattr(node, prop + "_angle"),
                              getattr(node, prop + "_gradient_type"), getattr(node, prop + "_origin"),
                              getattr(node, prop + "_distance"), getattr(node, prop + "_gradient_scale"),
                              tuple(canvas_gradient_extra_stops(node, prop)),
                              getattr(node, prop + "_interpolation"))
    return tuple(start)


def canvas_gradient_distance(color):
    base = color.distance or (abs(math.cos(color.angle)) + abs(math.sin(color.angle))
                              if color.kind == 'LINEAR' else .5)
    return base * color.scale


def canvas_gradient_samples(color):
    return ((0., tuple(color)), *sorted(color.stops, key=lambda stop: stop[0]), (1., color.end))


def canvas_gradient_weights(factor, interpolation):
    if interpolation == 'SMOOTH':
        factor = factor * factor * (3 - 2 * factor)
    if interpolation == 'BSPLINE':
        t = factor
        u = 1 - t
        return (u ** 3 / 6, (3 * t ** 3 - 6 * t * t + 4) / 6,
                (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6, t ** 3 / 6)
    return (0, 1 - factor, factor, 0)


def canvas_gradient_mix(color, factor, samples=None):
    samples = canvas_gradient_samples(color) if samples is None else samples
    if factor <= 0:
        return samples[0][1]
    if factor >= 1:
        return samples[-1][1]
    right = next(i for i in range(1, len(samples)) if samples[i][0] > factor)
    left = right - 1
    start, a = samples[left]
    end, b = samples[right]
    if color.interpolation == 'CONSTANT':
        return a
    t = (factor - start) / (end - start)
    previous = samples[left - 1][1] if left else tuple(2*x-y for x,y in zip(a,b))
    following = samples[right + 1][1] if right + 1 < len(samples) else tuple(2*y-x for x,y in zip(a,b))
    weights = canvas_gradient_weights(t, color.interpolation)
    return tuple(max(0, min(1, sum(value * weight for value, weight in zip(channels, weights))))
                 for channels in zip(previous, a, b, following))


def draw_canvas_paint_controls(layout, owner, prop, label):
    is_canvas = isinstance(owner, ArmoryCanvasTree)
    tree = owner if is_canvas else owner.id_data
    node_name = "" if is_canvas else owner.name
    paint = layout.column(align=True)
    row = paint.row(align=True)
    row.label(text=label or prop)
    row.prop(owner, prop + "_paint", expand=True)
    if getattr(owner, prop + "_paint") == 'GRAD':
        row.prop(owner, prop + "_gradient_type", text="")
        operator = row.operator("node.armory_canvas_gradient_tool", text="", icon='ORIENTATION_GLOBAL',
                                depress=_canvas_gradient_tools.get(tree.session_uid) == (node_name, prop))
        operator.node_name, operator.slot = node_name, prop
        colors = paint.row(align=True)
        colors.prop(owner, prop, text="Start")
        colors.prop(owner, prop + "_end")
        settings = paint.row(align=True)
        settings.prop(owner, prop + "_angle")
        settings.prop(owner, prop + "_distance")
        paint.prop(owner, prop + "_gradient_scale")
        paint.prop(owner, prop + "_interpolation")
        stop_row = paint.row(align=True)
        for action, icon in (("ADD", 'ADD'), ("REMOVE", 'REMOVE')):
            item = stop_row.row(align=True)
            count = getattr(owner, prop + "_stop_count")
            item.enabled = (count < _CANVAS_GRADIENT_EXTRA_STOPS) if action == "ADD" else count > 0
            op = item.operator("node.armory_canvas_gradient_stops", icon=icon,
                               text="Add Stop" if action == "ADD" else "")
            op.node_name, op.slot, op.action, op.index = node_name, prop, action, max(0, count - 1)
        for index in range(getattr(owner, prop + "_stop_count")):
            position, color = canvas_gradient_stop_properties(prop, index)
            stop_row = paint.row(align=True)
            stop_row.prop(owner, position, text=f"Stop {index + 1}", slider=True)
            stop_row.prop(owner, color, text="")
            op = stop_row.operator("node.armory_canvas_gradient_stops", icon='X', text="")
            op.node_name, op.slot, op.action, op.index = node_name, prop, "REMOVE", index
    else:
        paint.prop(owner, prop, text="")

def canvas_gradient_factor(color, uv):
    x, y = (uv[i] - color.origin[i] for i in range(2))
    c, s = math.cos(color.angle), math.sin(color.angle)
    along, across = x * c + y * s, y * c - x * s
    distance = max(1e-6, canvas_gradient_distance(color))
    if color.kind == 'LINEAR':
        factor = .5 + along / distance
    elif color.kind == 'REFLECT':
        factor = abs(along) / distance
    elif color.kind == 'RADIAL':
        factor = math.hypot(along, across) / distance
    elif color.kind == 'DIAMOND':
        factor = (abs(along) + abs(across)) / distance
    elif color.kind == 'SQUARE':
        factor = max(abs(along), abs(across)) / distance
    else:
        factor = ((math.atan2(across, along) / math.tau) % 1.0) / color.scale
    return max(0, min(1, factor))


# Screen-space element basis. The shader interpolates local coordinates before sampling.
_canvas_gradient_basis = None
_canvas_gradient_shader = None
_CANVAS_GRADIENT_GLSL = """
    float canvasGradientFactor(vec2 uv, vec4 geometry, vec2 origin) {
        vec2 delta = uv - origin;
        float along = dot(delta, geometry.xy);
        float across = dot(delta, vec2(-geometry.y, geometry.x));
        float distance = max(geometry.z, 0.000001);
        int kind = int(geometry.w);
        if (kind == 0) return clamp(0.5 + along / distance, 0.0, 1.0);
        if (kind == 1) return clamp(abs(along) / distance, 0.0, 1.0);
        if (kind == 2) return clamp(length(vec2(along, across)) / distance, 0.0, 1.0);
        if (kind == 3) return clamp((abs(along) + abs(across)) / distance, 0.0, 1.0);
        if (kind == 5) return clamp(max(abs(along), abs(across)) / distance, 0.0, 1.0);
        return abs(along) + abs(across) < 0.000001 ? 0.0 :
            clamp(fract(atan(across, along) / 6.28318530718) / gradientScale, 0.0, 1.0);
    }

    vec4 canvasGradientColor(float factor) {
        int count = gradientStopCount;
        if (factor <= 0.0) return texelFetch(gradientStops, ivec2(0, 0), 0);
        if (factor >= 1.0) return texelFetch(gradientStops, ivec2(count - 1, 0), 0);
        int right = 1;
        for (int i = 1; i < count - 1; ++i) {
            if (texelFetch(gradientStops, ivec2(i, 1), 0).x > factor) break;
            right = i + 1;
        }
        int left = right - 1;
        vec4 a = texelFetch(gradientStops, ivec2(left, 0), 0);
        vec4 b = texelFetch(gradientStops, ivec2(right, 0), 0);
        if (gradientInterpolation == 1) return a;
        float p = texelFetch(gradientStops, ivec2(left, 1), 0).x;
        float q = texelFetch(gradientStops, ivec2(right, 1), 0).x;
        float t = clamp((factor - p) / max(0.000001, q - p), 0.0, 1.0);
        if (gradientInterpolation == 2) t = t*t*(3.0 - 2.0*t);
        if (gradientInterpolation != 3) return mix(a, b, t);
        vec4 prev = left > 0 ? texelFetch(gradientStops, ivec2(left - 1, 0), 0) : 2.0*a - b;
        vec4 next = right + 1 < count ? texelFetch(gradientStops, ivec2(right + 1, 0), 0) : 2.0*b - a;
        float u = 1.0 - t, t2 = t*t, t3 = t2*t;
        return clamp((prev*u*u*u + a*(3.0*t3 - 6.0*t2 + 4.0)
            + b*(-3.0*t3 + 3.0*t2 + 3.0*t + 1.0) + next*t3) / 6.0, 0.0, 1.0);
    }
"""


def canvas_gradient_basis(corners):
    origin = Vector(corners[3])
    axes = Matrix((Vector(corners[2]) - origin, Vector(corners[0]) - origin))
    return origin, axes.transposed().inverted_safe()


def canvas_active_gradient_basis():
    global _canvas_gradient_basis
    if _canvas_gradient_basis is not None and len(_canvas_gradient_basis) == 4:
        _canvas_gradient_basis = canvas_gradient_basis(_canvas_gradient_basis)
    return _canvas_gradient_basis


def canvas_gradient_uv(point, basis=None):
    if basis is None:
        basis = canvas_active_gradient_basis()
    if basis is None:
        return (.5, .5)
    origin, inverse = basis
    return tuple(inverse @ (Vector(point) - origin))


def canvas_add_gradient_uniforms(info, slot):
    info.sampler(slot, 'FLOAT_2D', "gradientStops")
    info.push_constant('INT', "gradientStopCount")
    info.push_constant('INT', "gradientInterpolation")
    info.push_constant('FLOAT', "gradientScale")
    info.push_constant('VEC4', "gradientGeometry")
    info.push_constant('VEC2', "gradientOrigin")


@lru_cache(maxsize=96)
def canvas_gradient_texture(samples):
    values = [channel for _, ink in samples for channel in ink]
    values.extend(channel for position, _ in samples for channel in (position, 0., 0., 0.))
    buffer = gpu.types.Buffer('FLOAT', len(values), values)
    return gpu.types.GPUTexture((len(samples), 2), format='RGBA32F', data=buffer)


def canvas_bind_gradient(shader, color):
    gradient = isinstance(color, CanvasGradient)
    samples = canvas_gradient_samples(color) if gradient else ((0., (1., 1., 1., 1.)),)
    shader.uniform_sampler("gradientStops", canvas_gradient_texture(samples))
    shader.uniform_int("gradientStopCount", len(samples) if gradient else 0)
    shader.uniform_int("gradientInterpolation",
                       _CANVAS_GRADIENT_INTERPOLATIONS.index(color.interpolation) if gradient else 0)
    shader.uniform_float("gradientScale", color.scale if gradient else 1.)
    shader.uniform_float("gradientOrigin", color.origin if gradient else (.5, .5))
    shader.uniform_float("gradientGeometry", (
        math.cos(color.angle), math.sin(color.angle), canvas_gradient_distance(color),
        _CANVAS_GRADIENT_TYPE_IDS.index(color.kind),
    ) if gradient else (1, 0, 1, 0))


def canvas_gradient_shader():
    global _canvas_gradient_shader
    if _canvas_gradient_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("armory_canvas_gradient")
        interface.smooth('VEC2', "uv")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', "transform")
        canvas_add_gradient_uniforms(info, 0)
        info.vertex_in(0, 'VEC2', "pos")
        info.vertex_in(1, 'VEC2', "localUV")
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source("void main() { uv = localUV; gl_Position = transform * vec4(pos, 0, 1); }")
        info.fragment_source(_CANVAS_GRADIENT_GLSL + """
            void main() {
                fragColor = canvasGradientColor(canvasGradientFactor(uv, gradientGeometry, gradientOrigin));
            }
        """)
        _canvas_gradient_shader = gpu.shader.create_from_info(info)
    return _canvas_gradient_shader


def canvas_draw_paint(shader, primitive, points, color):
    if not points:
        return
    if isinstance(color, CanvasGradient) and not canvas_draw_enabled("view_gradients"):
        color = tuple(color)
    if isinstance(color, CanvasGradient):
        basis = canvas_active_gradient_basis()
        if basis is None:
            (left, right), (bottom, top) = canvas_bounds(points)
            basis = canvas_gradient_basis(((left, bottom), (right, bottom), (right, top), (left, top)))
        gradient_shader = canvas_gradient_shader()
        gradient_shader.bind()
        gradient_shader.uniform_float("transform", gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
        canvas_bind_gradient(gradient_shader, color)
        batch_for_shader(gradient_shader, primitive, {
            'pos': points, 'localUV': [canvas_gradient_uv(point, basis) for point in points],
        }).draw(gradient_shader)
        shader.bind()
    else:
        shader.bind()
        shader.uniform_float("color", color)
        batch_for_shader(shader, primitive, {'pos': points}).draw(shader)


def canvas_preview_ink(node, color, *, text=False):
    if not node.disabled or int(node.armory_type) not in CANVAS_DISABLED_TYPES:
        return color
    tint = canvas_theme_palette(node.id_data)['disabled_text' if text else 'disabled']
    r, g, b, alpha = color
    level = .175 + .65 * (.2126 * r + .7152 * g + .0722 * b)
    if level < .5:
        rgb = tuple(channel * 2 * level for channel in tint[:3])
    else:
        rgb = tuple(channel + (1 - channel) * (2 * level - 1) for channel in tint[:3])
    result = (*rgb, alpha)
    if isinstance(color, CanvasGradient):
        return color.with_colors(result, canvas_preview_ink(node, color.end, text=text),
                                 lambda ink: canvas_preview_ink(node, ink, text=text))
    return result


_canvas_draw_opacity = 1.0


def display_rgba(linear_rgba):
    """Convert to display RGB and apply the current element opacity."""
    color = (linear_to_srgb_channel(linear_rgba[0]),
             linear_to_srgb_channel(linear_rgba[1]),
             linear_to_srgb_channel(linear_rgba[2]),
             float(linear_rgba[3]) * _canvas_draw_opacity)
    if isinstance(linear_rgba, CanvasGradient):
        return linear_rgba.with_colors(color, display_rgba(linear_rgba.end), display_rgba)
    return color

def clean_number(val):
    r = round(float(val), 2)
    return int(r) if r.is_integer() else r

def canvas_grid_snap_step(tree):
    return tree.grid_size / tree.grid_subdivisions if tree.grid_subdivide else tree.grid_size


def snap_val(val, step, enabled):
    if not enabled or step <= 0:
        return int(round(val))
    return round(round(val / step) * step)

def get_ordered_canvas_nodes(ntree):
    nodes = [n for n in ntree.nodes if isinstance(n, ArmoryCanvasNodeBase)]
    nodes.sort(key=lambda n: n.z_order)
    return nodes

def normalize_z_orders(ntree):
    nodes = get_ordered_canvas_nodes(ntree)
    for idx, node in enumerate(nodes):
        if node.z_order != idx:
            node.z_order = idx
    return nodes

def get_parent_node(node):
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == node.id_data:
        return cache['parents'].get(node)
    if "Parent" in node.outputs and node.outputs["Parent"].is_linked:
        cand = node.outputs["Parent"].links[0].to_node
        if isinstance(cand, ArmoryCanvasNodeBase):
            return cand
    if "Parent" in node.inputs and node.inputs["Parent"].is_linked:
        cand = node.inputs["Parent"].links[0].from_node
        if isinstance(cand, ArmoryCanvasNodeBase):
            return cand
    return None

def get_direct_children(ntree, parent_node):
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == ntree:
        return list(cache['children'].get(parent_node, ()))
    kids = [
        n for n in get_ordered_canvas_nodes(ntree)
        if get_parent_node(n) == parent_node
    ]
    kids.sort(key=lambda n: (n.z_order, n.name))
    return kids

LAYOUT_CONTAINER_TYPES = {3}

CANVAS_DISABLED_TYPES = {2, 6, 7, 8, 9, 10, 11, 20}
CANVAS_THEME_ROLES = {
    'normal': 'ACCENT_COL', 'hover': 'ACCENT_HOVER_COL', 'pressed': 'ACCENT_SELECT_COL',
    'disabled': 'DISABLED_COL', 'text': 'TEXT_COL', 'muted': 'LABEL_COL', 'disabled_text': 'DISABLED_TEXT_COL',
    'outline': 'SEPARATOR_COL', 'field': 'PANEL_BG_COL', 'highlight': 'HIGHLIGHT_COL',
    'slider': 'HIGHLIGHT_COL', 'slider_hover': 'ACCENT_HOVER_COL', 'slider_drag': 'ACCENT_SELECT_COL',
    'switch_hover': 'ACCENT_HOVER_COL',
    'switch_active': 'ACCENT_SELECT_COL', 'white': 'BUTTON_TEXT_COL',
}


def canvas_theme_palette(tree):
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == tree:
        if 'theme_palette' not in cache:
            cache['theme_palette'] = {role: canvas_theme_color(tree, key) for role, key in CANVAS_THEME_ROLES.items()}
        return cache['theme_palette']
    return {role: canvas_theme_color(tree, key) for role, key in CANVAS_THEME_ROLES.items()}


def canvas_has_pressed_visual(node):
    return node.armory_type != '7' and not (node.armory_type == '6' and node.control_variant == 'SWITCH')


def canvas_interactive_state(node):
    preview = _canvas_simulations.get(node.id_data.as_pointer()) or {}
    if node.disabled:
        return 'normal'
    if not canvas_has_pressed_visual(node):
        return 'normal'
    if preview.get('pressed') == node.name:
        return 'pressed'
    if preview.get('hover') == node.name:
        return 'hover'
    return node.simulation_state.lower()


def canvas_interactive_color(node, state):
    if state == 'normal' and node.use_element_color:
        return canvas_paint_color(node, "element_color")
    if state == 'pressed' and node.armory_type == '2' and node.use_press_override:
        return canvas_paint_color(node, "color_press")
    if (state == 'hover' or (state == 'pressed' and node.armory_type != '2')) and node.use_hover_override:
        return canvas_paint_color(node, "color_hover")
    if node.armory_type == '2' and state == 'normal':
        return canvas_element_color(node, 2)
    if node.armory_type == '2' and state != 'disabled':
        key = {'normal': 'BUTTON_COL', 'hover': 'BUTTON_HOVER_COL',
               'pressed': 'BUTTON_PRESSED_COL'}[state]
        return canvas_button_theme_color(node, key)
    return canvas_theme_color(node.id_data, CANVAS_THEME_ROLES[state])


CANVAS_STYLE_TYPES = {2, 12, 13, 14, 15, 16, 17}
CANVAS_FILLED_SHAPES = {13: 12, 15: 14, 17: 16}
CANVAS_OUTLINE_SHAPES = {filled: outline for outline, filled in CANVAS_FILLED_SHAPES.items()}
CANVAS_SHAPE_TYPES = CANVAS_FILLED_SHAPES.keys() | CANVAS_OUTLINE_SHAPES.keys()


def canvas_shape_type(kind):
    return CANVAS_OUTLINE_SHAPES.get(kind, kind)
CANVAS_RADIUS_TYPES = {2, 12, 13}
CANVAS_PREVIEW_RADIUS_TYPES = CANVAS_RADIUS_TYPES | {3, 6, 7, 8, 10, 11, 18, 20}


def canvas_preview_radius(node, zoom, default=0):
    if not canvas_draw_enabled("view_rounded"):
        return 0
    zoom *= canvas_entire_style_scale(node)
    if node.use_corner_radii:
        top_left, top_right, bottom_left, bottom_right = node.corner_radii
        return tuple(value * zoom for value in (bottom_left, bottom_right, top_right, top_left))
    return node.get('corner_radius', default) * zoom


# Optional metadata is stored in one block so removing an override removes it
# from both new exports and round-tripped JSON.
CANVAS_ADDED_UI_PROPERTIES = (
    'layout_weighted', 'layout_weight', 'tab_group', 'tab_initial_index', 'header_behavior',
    'panel_open', 'tooltip_text', 'slider_minimum', 'slider_maximum', 'slider_step',
    'interactible', 'opacity', 'text_rotation', 'slider_style', 'slider_show_percentage', 'slider_text_outside',
    'slider_value_outside', 'progress_show_value', 'progress_show_percentage', 'progress_text_outside',
    'progress_value_outside', 'slider_show_value', 'text_background', 'use_corner_radii', 'font_style', 'font_source', 'tooltip_text_size', 'tooltip_image_size', 'container_ui', 'popup_menu', 'preview_drag_enabled', 'selectable', 'group_locked',
)

CANVAS_FEATURES = {
    'corner_radii': 'corner_radii',
    **{key: key for key in CANVAS_ADDED_UI_PROPERTIES},
    'progress_covered_text_color': 'progress_covered_text_color',
    'check_initial': 'preview_checked', 'radio_initial': 'preview_radio_selected',
    'combo_initial': 'preview_combo_index', 'slider_initial': 'preview_slider_value',
    'input_initial': 'preview_input_text',
    'pivot': 'pivot', 'min_size': 'min_size', 'max_size': 'max_size',
    'disabled': 'disabled', 'wrap': 'wrap_text', 'wrap_width': 'wrap_width',
    'slice_saved': 'slice_borders', 'slice_enabled': 'slice_enabled', 'slice': 'slice_borders', 'radius': 'corner_radius', 'shadow': 'shadow_enabled',
    'shadow_offset': 'shadow_offset', 'shadow_color': 'shadow_color',
    'offset_position': 'offset_position', 'offset_rotation': 'offset_rotation',
    'offset_scale': 'offset_scale_xy', 'offset_visual_only': 'offset_visual_only',
    'line': 'line_enabled', 'line_color': 'line_color', 'line_thickness': 'line_thickness',
    'line_position': 'line_position', 'text_padding_vertical': 'text_padding_vertical',
    'layout_margin': 'layout_margin', 'limit_child_margin': 'limit_child_margin',
    'child_margin': 'child_margin', 'character_spacing': 'character_spacing',
    'line_spacing': 'line_spacing', 'paragraph_spacing': 'paragraph_spacing',
    'scroll_bar_size': 'scroll_bar_size', 'scroll_bar_color': 'scroll_bar_color',
    'scroll_track_color': 'scroll_track_color',
    'mask_children': 'mask_children', 'scroll_content': 'scroll_content', 'scroll_axes': 'scroll_axes', 'variant': 'control_variant',
    'step_min': 'step_min', 'step_max': 'step_max', 'step': 'step_amount',
    'step_value': 'step_initial', 'switch_value': 'switch_initial', 'radio_style': 'radio_style',
}


# The active draw/hit-test scope points to cached canvas-space data.
_canvas_geometry = {}
_canvas_hierarchies = {}
_canvas_frame_samples = {}
_canvas_grid_batches = {}


def active_layout_parent(node, *, preview=True):
    parent = get_parent_node(node)
    if (parent is not None and int(parent.armory_type) in LAYOUT_CONTAINER_TYPES
            and not canvas_is_layer(parent) and canvas_layout_direction(parent, preview=preview) != 'NONE' and not node.ignore_parent_layout):
        return parent
    return None


def layout_child_box(tree, node, *, preview=True, visited=None):
    parent = active_layout_parent(node, preview=preview)
    if parent is None or (visited is not None and parent in visited) or not node.visible:
        return None
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == tree and preview:
        groups = cache['groups']
        if parent not in groups:
            groups[parent] = calculate_layout_group_boxes(tree, parent, preview, {node} if visited is None else visited | {node})
        return groups[parent].get(node)
    return calculate_layout_group_boxes(tree, parent, preview, {node} if visited is None else visited | {node}).get(node)


def canvas_size_limits(node, axis):
    minimum = max(1, canvas_layer_pixels(node, node.min_size[axis]))
    maximum = max(minimum, canvas_layer_pixels(node, node.max_size[axis])) if node.max_size[axis] else 2147483647
    return minimum, maximum


def clamp_canvas_size(node, axis, size):
    minimum, maximum = canvas_size_limits(node, axis)
    return max(minimum, min(maximum, size))


def canvas_child_margin_axis(parent, axis, extent):
    margins = tuple(canvas_layer_pixels(parent, value) for value in parent.child_margin)
    leading = min(margins[axis * 2], max(0, extent - 1))
    trailing = min(margins[axis * 2 + 1], max(0, extent - leading - 1))
    return leading, extent - trailing


def canvas_child_margin_bounds(node, axis, visited=None, *, preview=True):
    parent = get_parent_node(node)
    if parent is None or not parent.limit_child_margin or (visited is not None and parent in visited):
        return None
    ancestors = {node} if visited is None else visited | {node}
    extent = canvas_element_size(parent, ('width', 'height')[axis], ancestors, preview=preview)
    return canvas_child_margin_content_bounds(parent, axis, extent)


def canvas_child_margin_content_bounds(parent, axis, extent):
    if canvas_scroll_enabled(parent):
        extent -= canvas_scroll_gutters(parent, extent, extent)[axis]
        if parent.scroll_axes[axis]:
            extent = max(extent, round(parent.scroll_content[axis] * canvas_entire_style_scale(parent)))
    return canvas_child_margin_axis(parent, axis, extent)


def canvas_limit_child_position(node, position, size, *, preview=True):
    result = list(position)
    for axis, extent in enumerate(size):
        bounds = canvas_child_margin_bounds(node, axis, preview=preview)
        if bounds is not None:
            start, end = bounds
            result[axis] = max(start, min(end - extent, result[axis]))
    return tuple(result)


def canvas_margin_sizes(node, *, preview=True):
    left, right, top, bottom = (canvas_layer_pixels(node, value) for value in canvas_responsive_value(node, 'margin', node.layout_margin, preview=preview))
    return (left + right, top + bottom)


def canvas_outer_size_limits(node, axis, *, preview=True):
    margin = canvas_margin_sizes(node, preview=preview)[axis]
    return tuple(limit + margin for limit in canvas_size_limits(node, axis))


def clamp_canvas_outer_size(node, axis, size, *, preview=True):
    margin = canvas_margin_sizes(node, preview=preview)[axis]
    return clamp_canvas_size(node, axis, size - margin) + margin


def canvas_margin_box(node, position, size, *, preview=True):
    left, right, top, bottom = (canvas_layer_pixels(node, value) for value in canvas_responsive_value(node, 'margin', node.layout_margin, preview=preview))
    return (position[0] + left, position[1] + top,
            size[0] - left - right, size[1] - top - bottom)


def canvas_grid_boxes(parent, children, available, origin, *, preview=True):
    columns = parent.grid_columns
    rows = max(parent.grid_rows, (len(children) + columns - 1) // columns)
    boxes = {}
    for index, child in enumerate(children):
        cell = (index % columns, index // columns)
        position, size = [], []
        for axis, count in enumerate((columns, rows)):
            gap = min(canvas_layout_spacing(parent, preview=preview), max(0, (available[axis] - count) // max(1, count - 1))) if count > 1 else 0
            usable = max(count, available[axis] - gap * (count - 1))
            quotient, remainder = divmod(usable, count)
            start = cell[axis] * (quotient + gap) + min(cell[axis], remainder)
            cell_size = quotient + (cell[axis] < remainder)
            child_size = clamp_canvas_outer_size(child, axis, cell_size, preview=preview)
            align = int(parent.layout_child_alignment)
            factor = ((align % 3) if axis == 0 else (align // 3)) / 2
            position.append(origin[axis] + start + round((cell_size - child_size) * factor))
            size.append(child_size)
        boxes[child] = canvas_margin_box(child, position, size, preview=preview)
    return boxes


def grow_canvas_slots(slots, flexible, children, main, free, *, preview=True):
    while flexible and free > 0:
        share, remainder = divmod(free, len(flexible))
        remaining = []
        distributed = 0
        for order, index in enumerate(flexible):
            room = max(0, canvas_outer_size_limits(children[index], main, preview=preview)[1] - slots[index])
            extra = min(room, share + (order < remainder))
            slots[index] += extra
            distributed += extra
            if room > extra:
                remaining.append(index)
        if distributed == 0:
            break
        free -= distributed
        flexible = remaining


def calculate_layout_group_boxes(tree, parent, preview, visited):
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == tree:
        children = cache['children'].get(parent, ())
    else:
        children = get_direct_children(tree, parent)
    children = [child for child in children if child.visible and not child.ignore_parent_layout]
    if not children:
        return {}
    if parent.layout_reverse:
        children.reverse()
    left, right, top, bottom = (canvas_layer_pixels(parent, value) for value in parent.layout_padding)
    ancestors = set() if visited is None else visited
    width = canvas_element_size(parent, 'width', ancestors, preview=preview)
    height = canvas_element_size(parent, 'height', ancestors, preview=preview)
    width, height = canvas_scroll_viewport_size(parent, width, height)
    width, height = (max(size, round(parent.scroll_content[axis] * canvas_entire_style_scale(parent))) if parent.scroll_axes[axis] else size
                     for axis, size in enumerate((width, height)))
    if parent.limit_child_margin:
        x0, x1 = canvas_child_margin_axis(parent, 0, width)
        y0, y1 = canvas_child_margin_axis(parent, 1, height)
        left, right = left + x0, right + width - x1
        top, bottom = top + y0, bottom + height - y1
    available = (max(0, width - left - right), max(0, height - top - bottom))
    direction = canvas_layout_direction(parent, preview=preview)
    if direction == 'GRID':
        return canvas_grid_boxes(parent, children, available, (left, top), preview=preview)
    sizes = [[clamp_canvas_size(child, 0, canvas_layer_pixels(child, canvas_layout_preferred(child, 'width', preview=preview), preview=preview)),
              clamp_canvas_size(child, 1, canvas_layer_pixels(child, canvas_layout_preferred(child, 'height', preview=preview), preview=preview))] for child in children]
    margins = [canvas_margin_sizes(child, preview=preview) for child in children]
    main = 0 if direction == 'HORIZONTAL' else 1
    cross = 1 - main
    spacing = canvas_layout_spacing(parent, preview=preview)
    if parent.layout_use_child_scale:
        footprints = [[extent * (1 if child.offset_visual_only else child.offset_scale_xy[axis])
                       for axis, extent in enumerate(size)]
                      for child, size in zip(children, sizes)]
        alignment = int(parent.layout_child_alignment)
        align = (alignment % 3 / 2, alignment // 3 / 2)
        occupied = sum(size[main] + margin[main] for size, margin in zip(footprints, margins)) + spacing * (len(children) - 1)
        cursor = (available[main] - occupied) * align[main]
        boxes = {}
        for child, size, footprint, margin in zip(children, sizes, footprints, margins):
            position = [left, top]
            position[main] += cursor + (footprint[main] - size[main]) / 2
            position[cross] += ((available[cross] - footprint[cross] - margin[cross]) * align[cross]
                                + (footprint[cross] - size[cross]) / 2)
            outer_size = [extent + extra for extent, extra in zip(size, margin)]
            boxes[child] = canvas_margin_box(child, list(map(round, position)), outer_size, preview=preview)
            cursor += footprint[main] + margin[main] + spacing
        return boxes
    sizes = [[extent + extra for extent, extra in zip(size, margin)]
             for size, margin in zip(sizes, margins)]
    control = parent.layout_control_size
    if parent.layout_proportional or parent.layout_weighted:
        if parent.layout_weighted:
            weights = [child.layout_weight for child in children]
            if parent.container_ui == 'SPLIT' and len(children) == 2:
                share = simulation_value(parent, 'split', weights[0] / sum(weights))
                weights = [share, 1 - share]
            usable = max(0, available[main] - spacing * (len(children) - 1))
            total = sum(weights)
            edges = [0]
            accumulated = 0
            for weight in weights:
                accumulated += weight
                edges.append(round(usable * accumulated / total))
            weighted_slots = [right - left for left, right in zip(edges, edges[1:])]
        count = len(children)
        minimum_slot = max(canvas_outer_size_limits(child, main, preview=preview)[0] if control[main] else size[main]
                           for child, size in zip(children, sizes))
        usable = max(available[main] - spacing * (count - 1), minimum_slot * count)
        share, remainder = divmod(usable, count)
        alignment = int(parent.layout_child_alignment)
        align = (alignment % 3 / 2, alignment // 3 / 2)
        cursor = 0
        boxes = {}
        for index, (child, size) in enumerate(zip(children, sizes)):
            slots = list(available)
            slots[main] = weighted_slots[index] if parent.layout_weighted else share + (index < remainder)
            position = [left, top]
            position[main] += cursor
            for axis, slot in enumerate(slots):
                if control[axis] or (parent.layout_weighted and axis == main):
                    size[axis] = clamp_canvas_outer_size(child, axis, slot, preview=preview)
                position[axis] += round((slot - size[axis]) * align[axis])
            boxes[child] = canvas_margin_box(child, position, size, preview=preview)
            cursor += slots[main] + spacing
        return boxes

    controlled_axes = int(control[0]) | (int(control[1]) << 1)
    stretch = [canvas_layout_stretch(child, preview=preview) & controlled_axes for child in children]
    force = parent.layout_force_expand
    alignment = int(parent.layout_child_alignment)
    align = ((alignment % 3) / 2, (alignment // 3) / 2)

    # Flexible children share space after preferred sizes and spacing are reserved.
    minimums = [canvas_outer_size_limits(child, main, preview=preview)[0] for child in children]
    slots = [minimum if mask & (1 << main) else size[main]
             for size, mask, minimum in zip(sizes, stretch, minimums)]
    flexible = [i for i, mask in enumerate(stretch) if force[main] or mask & (1 << main)]
    free = available[main] - sum(slots) - spacing * (len(slots) - 1)
    if free < 0 and control[main]:
        shrink_capacity = sum(size - minimum for size, minimum in zip(slots, minimums))
        shrink = min(-free, shrink_capacity)
        # Round cumulative shares to keep the allocation exact.
        used = 0
        capacity_seen = 0
        for i, size in enumerate(slots):
            capacity_seen += size - minimums[i]
            target = round(shrink * capacity_seen / shrink_capacity) if shrink_capacity else 0
            slots[i] -= target - used
            used = target
        free += shrink
    grow_canvas_slots(slots, flexible, children, main, free, preview=preview)

    occupied = sum(slots) + spacing * (len(slots) - 1)
    cursor = round((available[main] - occupied) * align[main])
    cross_slot = max(1, available[cross])
    boxes = {}
    for index, child in enumerate(children):
        width_height = sizes[index]
        if stretch[index] & (1 << main) or control[main]:
            width_height[main] = slots[index]
        if stretch[index] & (1 << cross) or (control[cross] and force[cross]):
            width_height[cross] = cross_slot
        elif control[cross]:
            width_height[cross] = min(width_height[cross], cross_slot)

        width_height[cross] = clamp_canvas_outer_size(child, cross, width_height[cross], preview=preview)
        coordinates = [left, top]
        coordinates[main] += cursor + round((slots[index] - width_height[main]) * align[main])
        coordinates[cross] += round((available[cross] - width_height[cross]) * align[cross])
        boxes[child] = canvas_margin_box(child, coordinates, width_height, preview=preview)
        cursor += slots[index] + spacing
    return boxes


def layout_child_position(tree, node, *, preview=True):
    box = layout_child_box(tree, node, preview=preview)
    return box[:2] if box is not None else None


def select_radio_in_group(ntree, container_node, selected_radio):
    for child in get_direct_children(ntree, container_node):
        if int(child.armory_type) == 7:
            child.preview_radio_selected = (child == selected_radio)

def node_has_children(node):
    if "Children" in node.inputs and node.inputs["Children"].is_linked:
        return True
    if "Children" in node.outputs and node.outputs["Children"].is_linked:
        return True
    return False

def locked_group_for(node, parent_of=get_parent_node):
    """Return the outermost locked parent that owns this element's selection."""
    group = None
    visited = {node}
    parent = parent_of(node)
    while parent is not None and parent not in visited:
        visited.add(parent)
        if parent.children_locked:
            group = parent
        parent = parent_of(parent)
    return group


def canvas_layer_blocks_selection(node, parent_of=get_parent_node):
    parent = parent_of(node)
    visited = {node}
    while parent is not None and parent not in visited:
        if not parent.selectable and canvas_is_layer(parent, parent_of):
            return True
        visited.add(parent)
        parent = parent_of(parent)
    return False


def element_selection_locked(node):
    return (not node.selectable or locked_group_for(node) is not None
            or canvas_layer_blocks_selection(node))


def canvas_is_layer(node, parent_of=get_parent_node):
    return node.canvas_layer and node.armory_type == '3' and parent_of(node) is None


def canvas_layer_scaler(node, *, preview=True):
    if node.layer_scale_mode == 'CONSTANT':
        return node.layer_scale_factor
    if node.layer_scale_mode == 'PHYSICAL':
        units = {'POINTS': 72., 'PICAS': 6., 'INCHES': 1., 'CM': 2.54, 'MM': 25.4}
        dpi = node.layer_screen_dpi or node.layer_fallback_dpi
        return dpi / units[node.layer_physical_unit]
    if node.layer_scale_mode == 'ENTIRE':
        width, height = canvas_layout_target_size(node.id_data, preview=preview)
        ref_width, ref_height = node.layer_reference_size
        return min(width / ref_width, height / ref_height)
    if node.layer_scale_mode == 'SCREEN':
        width, height = (canvas_preview_resolution(node.id_data) if preview else canvas_oriented_size(node.id_data))
        reference_width, reference_height = node.layer_reference_size
        x, y = width / reference_width, height / reference_height
        if node.layer_screen_match == 'EXPAND':
            return min(x, y)
        if node.layer_screen_match == 'SHRINK':
            return max(x, y)
        match = node.layer_size_match
        return math.exp((1 - match) * math.log(x) + match * math.log(y))
    return 1.0


_LAYER_SCALER_FIELDS = (
    'layer_scale_mode', 'layer_scale_factor', 'layer_reference_size', 'layer_screen_match',
    'layer_size_match', 'layer_physical_unit', 'layer_screen_dpi', 'layer_fallback_dpi',
)


def canvas_layout_target_size(tree, *, preview=True):
    if preview and tree.as_pointer() not in _canvas_exports:
        return canvas_preview_size(tree)
    return canvas_oriented_size(tree)


def canvas_layer_frame(layer, *, preview=True):
    tree = layer.id_data
    if layer.layer_scale_mode != 'ENTIRE':
        width, height = canvas_preview_size(tree) if preview else canvas_oriented_size(tree)
        return 0, 0, width, height
    width, height = canvas_layout_target_size(tree, preview=preview)
    scale = canvas_layer_scaler(layer, preview=preview)
    ref_width, ref_height = layer.layer_reference_size
    fitted_width = min(width, max(1, round(ref_width * scale)))
    fitted_height = min(height, max(1, round(ref_height * scale)))
    return (width - fitted_width) // 2, (height - fitted_height) // 2, fitted_width, fitted_height


def canvas_entire_layout_layer(node):
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == node.id_data:
        # Most canvases use no fitted layers. Avoid ancestry checks in that case.
        if not cache.get('has_fitted_layers', False):
            return None
        values = cache.setdefault('fitted_layer_owners', {})
        parent_of = cache['parents'].get
    else:
        values = {}
        parent_of = get_parent_node
    path = set()
    current = node
    owner = None
    while current is not None and current not in path:
        if current in values:
            owner = values[current]
            break
        path.add(current)
        parent = parent_of(current)
        if parent is None:
            if current.canvas_layer and current.armory_type == '3' and current.layer_scale_mode == 'ENTIRE':
                owner = current
            break
        current = parent
    values.update(dict.fromkeys(path, owner))
    return owner


def canvas_layer_scale(node, *, preview=True):
    cache = _canvas_draw_cache if preview else None
    values = cache.setdefault('layer_scales', {}) if cache is not None and cache['tree'] == node.id_data else None
    if values is not None and node in values:
        return values[node]
    parent_of = cache['parents'].get if cache is not None and cache['tree'] == node.id_data else get_parent_node
    parent = parent_of(node)
    visited = {node}
    factor = 1.0
    while parent is not None and parent not in visited:
        if values is not None and parent in values and not canvas_is_layer(parent, parent_of):
            factor = values[parent]
            break
        visited.add(parent)
        if canvas_is_layer(parent, parent_of):
            if cache is not None and values is not None:
                layers = cache.setdefault('layer_scaler_values', {})
                if parent not in layers:
                    layers[parent] = canvas_layer_scaler(parent)
                factor = layers[parent]
            else:
                factor = canvas_layer_scaler(parent, preview=preview)
            visited.discard(parent)
            break
        parent = parent_of(parent)
    if values is not None:
        values.update(dict.fromkeys(visited, factor))
    return factor


def canvas_layer_pixels(node, value, *, preview=True):
    return round(value * canvas_layer_scale(node, preview=preview))


def canvas_set_scaled_position(node, axis, value):
    factor = canvas_layer_scale(node)
    node[axis] = value if factor == 1 else value / factor


def canvas_guide_layer(node, parent_of=get_parent_node):
    seen = set()
    while node is not None and node not in seen:
        parent = parent_of(node)
        if parent is None:
            return node if node.guide_layer and node.canvas_layer and node.armory_type == '3' else None
        seen.add(node)
        node = parent
    return None


def canvas_guide_blocks_pointer(node):
    guide = canvas_guide_layer(node)
    return guide is not None and canvas_artboard_edit_layer(node.id_data) != guide


def set_canvas_layer(node, value):
    tree = node.id_data
    old = bool(node.get('canvas_layer', False))
    if old == value:
        return
    eligible = node.armory_type == '3' and get_parent_node(node) is None
    children = get_direct_children(tree, node) if eligible else ()
    poses = [(child, canvas_element_pose(child, tree), child.width, child.height) for child in children]
    node['canvas_layer'] = value
    node['_canvas_layer_bounds'] = True
    invalidate_canvas_geometry(tree)
    for child, (center, angle), width, height in poses:
        if active_layout_parent(child) is not None:
            child.ignore_parent_layout = True
        child.width, child.height = width, height
        child.rotation += canvas_element_pose(child, tree)[1] - angle
        canvas_reposition_visual_center(tree, child, center, preserve_lock=False)


def migrate_canvas_layers(tree):
    for node in get_ordered_canvas_nodes(tree):
        if canvas_is_layer(node) and not node.get('_canvas_layer_bounds'):
            node['canvas_layer'] = False
            invalidate_canvas_geometry(tree)
            set_canvas_layer(node, True)


@persistent
def migrate_loaded_canvas_layers(_):
    _canvas_artboard_edits.clear()
    for tree in bpy.data.node_groups:
        if isinstance(tree, ArmoryCanvasTree) and tree.is_editable:
            migrate_canvas_layers(tree)
            sync_canvas_node_visibility(tree)
            if not tree.is_property_set("color_code_nodes"):
                apply_group_node_colors(tree, None)
            for node in tree.nodes:
                if isinstance(node, ArmoryCanvasNodeBase) and (node.click_action != 'NONE' or node.click_show_target):
                    migrate_canvas_click_behaviors(node)


def canvas_position_locked(node):
    return canvas_is_layer(node) or node.group_locked or locked_group_for(node) is not None


def update_canvas_selectable(node, context):
    tree = node.id_data
    sync_locked_group_selection(tree)
    sync_active_element_index(tree, tree.nodes.active)
    mark_tree_dirty(node, context)
    if context.area:
        context.area.tag_redraw()


def sync_locked_group_selection(tree):
    active = tree.nodes.active
    for node in tree.nodes:
        if isinstance(node, ArmoryCanvasNodeBase) and node.select and element_selection_locked(node):
            node.select = False
    if isinstance(active, ArmoryCanvasNodeBase):
        if element_selection_locked(active):
            tree.nodes.active = None


def set_canvas_group_locked(node, locked, include_parent=False):
    if locked_group_for(node) is not None:
        return False
    has_children = node_has_children(node)
    if not has_children or include_parent:
        node.group_locked = locked
    if has_children or canvas_is_layer(node):
        legacy_lock = node.children_locked and not node.get('_canvas_inherited_lock')
        if legacy_lock:
            for child in get_ordered_canvas_nodes(node.id_data):
                if is_ancestor_of(node, child):
                    child.group_locked = False
                    child.children_locked = False
        node.children_locked = locked
        node['_canvas_inherited_lock'] = True
    sync_locked_group_selection(node.id_data)
    return True


def is_hidden_by_collapsed_ancestor(node):
    visited = {node}
    curr = get_parent_node(node)
    while curr is not None and curr not in visited:
        if not getattr(curr, "outliner_expanded", True):
            return True
        visited.add(curr)
        curr = get_parent_node(curr)
    return False

def get_hierarchy_depth(node):
    depth = 0
    visited = {node}
    curr = get_parent_node(node)
    while curr is not None and curr not in visited:
        visited.add(curr)
        depth += 1
        curr = get_parent_node(curr)
    return depth

def is_ancestor_of(potential_ancestor, node, parent_of=get_parent_node):
    visited = {node}
    curr = parent_of(node)
    while curr is not None and curr not in visited:
        if curr == potential_ancestor:
            return True
        visited.add(curr)
        curr = parent_of(curr)
    return False

def set_node_parent(ntree, child_node, parent_node):
    if not ntree or not child_node or "Parent" not in child_node.outputs:
        return False

    if parent_node is not None:
        if canvas_is_layer(child_node) or parent_node == child_node:
            return False
        if getattr(parent_node, "id_data", None) != ntree:
            return False
        if "Children" not in parent_node.inputs:
            return False
        if is_ancestor_of(child_node, parent_node):
            return False

    stretch = child_node.stretch_mode != 'NONE'
    if stretch:
        width, height = child_node.width, child_node.height

    out_sock = child_node.outputs["Parent"]
    for link in list(out_sock.links):
        ntree.links.remove(link)

    if parent_node is not None:
        children_socket = parent_node.inputs["Children"]
        if children_socket.link_limit == 1:
            children_socket.link_limit = 4095
        ntree.links.new(out_sock, children_socket)
    if stretch:
        child_node.width, child_node.height = width, height
    if element_selection_locked(child_node):
        sync_locked_group_selection(ntree)
    return True

def build_hierarchical_outliner_order(ntree, all_nodes=None, parents=None):
    if all_nodes is None:
        all_nodes = get_ordered_canvas_nodes(ntree)

    parent_of = get_parent_node if parents is None else parents.get
    node_set = set(all_nodes)
    children_map = {node: [] for node in all_nodes}
    roots = []

    for node in all_nodes:
        parent = parent_of(node)
        if parent in node_set and parent != node and not is_ancestor_of(node, parent, parent_of):
            children_map[parent].append(node)
        else:
            roots.append(node)

    roots.sort(key=lambda node: (node.z_order, node.name))
    for children in children_map.values():
        children.sort(key=lambda node: (node.z_order, node.name))

    result = []
    visited = set()

    def walk(node, depth, is_last):
        if node in visited:
            return
        visited.add(node)
        result.append((node, depth, is_last))
        children = children_map.get(node, [])
        for child_index, child in enumerate(children):
            walk(child, depth + 1, child_index == len(children) - 1)

    for root_index, root in enumerate(roots):
        walk(root, 0, root_index == len(roots) - 1)

    for node in all_nodes:
        if node not in visited:
            walk(node, 0, True)

    return result

def canvas_preview_order(tree, order):
    preview = _canvas_simulations.get(tree.as_pointer())
    if preview is None:
        return order
    cache = canvas_geometry_cache(tree)
    stack = tuple(preview.get('window_stack', ()))
    cached = cache.get('preview_order')
    if cached is not None and cached[0] is order and cached[1] == stack:
        return cached[2]

    parent_of = cache['parents'].get
    modals = {node for node in order if node.armory_type == '3' and node.container_ui == 'MODAL'
              and not canvas_is_layer(node, parent_of)}
    if stack or modals:
        window_ranks = {name: index for index, name in enumerate(stack, 1)}
        # Paint order already puts parents before their children.
        ranks = {}
        for node in order:
            ranks[node] = (len(stack) + 1 if node in modals else
                           max(ranks.get(parent_of(node), 0), window_ranks.get(node.name, 0)))
        ordered = sorted(order, key=ranks.__getitem__)
    else:
        ordered = order
    cache['preview_order'] = (order, stack, ordered, tuple(node for node in ordered if node in modals))
    return ordered


def canvas_preview_modal(tree):
    cache = canvas_geometry_cache(tree)
    canvas_preview_order(tree, canvas_paint_order(tree))
    return next((node for node in reversed(cache['preview_order'][3]) if node.is_effectively_visible()), None)


def canvas_paint_order(tree):
    """Paint back to front, keeping each parent below its descendants."""
    shared = canvas_hierarchy_cache(tree)
    if 'order' in shared:
        return shared['order']
    hierarchy = shared['hierarchy']
    parent_of = shared['parents'].get
    nodes = {node for node, _depth, _last in hierarchy}
    order = []
    visited = set()

    def visit(node):
        if node in visited:
            return
        visited.add(node)
        parent = parent_of(node)
        if parent in nodes:
            visit(parent)
        order.append(node)

    for node, _depth, _last in reversed(hierarchy):
        visit(node)
    shared['order'] = order
    return order


def get_node_collection_index(ntree, target_node):
    if not ntree or target_node is None:
        return -1
    for index, node in enumerate(ntree.nodes):
        if node == target_node:
            return index
    return -1

def sync_active_element_index(ntree, active_node):
    global _UPDATING_PARENT_UI
    if _UPDATING_PARENT_UI or not ntree:
        return
    index = get_node_collection_index(ntree, active_node) if isinstance(active_node, ArmoryCanvasNodeBase) else -1
    if ntree.active_element_index != index:
        _UPDATING_PARENT_UI = True
        try:
            ntree.active_element_index = index
        finally:
            _UPDATING_PARENT_UI = False

# -------------------------------------------------------------------------
# Shared Serialization & Deserialization Helpers (Armory Asset Alignment)
# -------------------------------------------------------------------------
def get_default_armory_asset_dir():
    """Resolves the default Armory Assets directory relative to the blend file."""
    if bpy.data.is_saved:
        blend_dir = os.path.dirname(bpy.path.abspath(bpy.data.filepath))
        # Check standard Armory project layout (Assets folder or build folder)
        assets_dir = os.path.join(blend_dir, "Assets")
        if os.path.isdir(assets_dir):
            return assets_dir
        # Check compiled assets dir
        compiled_assets = os.path.join(blend_dir, "build_" + os.path.splitext(os.path.basename(bpy.data.filepath))[0], "compiled", "Assets")
        if os.path.isdir(compiled_assets):
            return compiled_assets
        return blend_dir
    return os.path.abspath(".")


def _canvas_read_sidecar(path):
    """Armory .files is a newline-separated list of file references."""
    if not os.path.isfile(path):
        return []
    with open(path, 'r', encoding='utf-8-sig') as stream:
        return [line.strip() for line in stream if line.strip()]


def canvas_blend_path(path):
    """Store a Blender-relative path when the project and file share a volume."""
    if bpy.data.filepath:
        try:
            return bpy.path.relpath(path)
        except ValueError:
            pass
    return path


def _canvas_export_asset_path(path, canvas_dir):
    """Keep exported asset references relative, including detached Windows drives."""
    try:
        reference = os.path.relpath(path, canvas_dir)
    except ValueError:
        from pathlib import Path
        from shutil import copy2
        from hashlib import sha256

        source = Path(path)
        folder = Path(canvas_dir)
        if folder.name.lower() == 'canvas' and folder.parent.name.lower() == 'bundled':
            folder = folder.parent.parent / 'Assets'
        source_key = sha256(os.path.normcase(path).encode('utf-8', errors='surrogatepass')).hexdigest()[:24]
        # Armory loads assets by basename. Keep the filename when staging the source.
        destination = folder / 'canvas-external-assets' / source_key / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        import tempfile
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            temporary = stream.name
        try:
            copy2(source, temporary)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)
        reference = os.path.relpath(destination, canvas_dir)
    return reference.replace(chr(92), '/')


def _canvas_resolve_asset(json_path, reference, name):
    """Resolve Armory paths against canvas location; never treat // as Blender-relative."""
    import ntpath
    base = os.path.dirname(os.path.abspath(json_path))
    ref = str(reference or '').replace('\\', '/')
    name = str(name or '')
    candidates = []
    def add(path):
        if path and path not in candidates:
            candidates.append(os.path.normpath(path))
    if ref and not ref.startswith('//'):
        if os.path.isabs(ref) or ntpath.isabs(ref):
            add(ref)
        else:
            add(os.path.join(base, ref))
    if ref.startswith('//'):
        # Armory virtual paths are not Blender's // paths.
        virtual = ref[2:]
        add(os.path.join(base, virtual))
        for ancestor in [base, *list(__import__('pathlib').Path(base).parents)]:
            add(os.path.join(str(ancestor), virtual))
    for filename in dict.fromkeys((os.path.basename(ref), os.path.basename(name.replace('\\', '/')))):
        if not filename:
            continue
        add(os.path.join(base, filename))
        add(os.path.join(base, '..', filename))
        for ancestor in [base, *list(__import__('pathlib').Path(base).parents)]:
            for folder in ('Sources', 'Bundled', 'Bundled/canvas', 'Assets', 'Assets/canvas'):
                add(os.path.join(str(ancestor), folder, filename))
    return next((v for v in candidates if os.path.isfile(v)), None)


def canvas_runtime_asset_name(node):
    # Keep an imported Armory alias while the editor shows the file basename.
    if node.asset_name == node.get('_armory_imported_display_name'):
        return node.get('_armory_imported_asset_name', node.asset_name)
    return node.asset_name


def canvas_bundle_selected_font(node, canvas_dir):
    if int(node.armory_type) not in TEXT_CAPABLE_TYPES and not canvas_has_window_title(node):
        return None
    from hashlib import sha256
    from pathlib import Path

    faces = canvas_theme_font_faces(node)
    if node.font_source == 'CUSTOM':
        custom = canvas_custom_font_faces(node)
        if not any(custom) and resolve_asset_type(node.asset_path) == 'FONT':
            return None
        faces = (*custom, *faces)
    for font in dict.fromkeys(faces):
        if font is None or font.filepath == '<builtin>':
            continue
        if Path(font.filepath).suffix.lower() != '.ttf':
            print(f"Armory Canvas: {font.name} is not a .ttf font; skipping it for runtime export")
            continue
        if font.packed_file:
            data = font.packed_file.data
        else:
            path = Path(bpy.path.abspath(font.filepath, library=font.library))
            if not path.is_file():
                continue
            data = path.read_bytes()
        folder = Path(canvas_dir)
        if folder.name.lower() == 'canvas' and folder.parent.name.lower() == 'bundled':
            folder = folder.parent.parent / 'Assets' / 'canvas-fonts'
        else:
            folder = folder / 'canvas-fonts'
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f"canvas_font_{sha256(data).hexdigest()[:24]}.ttf"
        if not destination.is_file() or destination.read_bytes() != data:
            destination.write_bytes(data)
        return destination.name, os.path.relpath(destination, canvas_dir).replace(chr(92), '/')
    return None


def _canvas_asset_ref(node, previous=None, canvas_dir=None):
    """Use the original Armory reference unless the user selects a new file."""
    previous = previous or {}
    raw = str(node.asset_path or '')
    name = str(canvas_runtime_asset_name(node) or '')
    old_ref = str(previous.get('file', ''))
    imported_path = str(node.get('_armory_imported_asset_path', ''))
    if old_ref and name == str(previous.get('name', '')) and raw == imported_path:
        source = node.id_data.get('_armory_canvas_source_path')
        staged = '/canvas-external-assets/' in '/' + old_ref.replace(chr(92), '/')
        if not (canvas_dir and raw and (staged or source and os.path.dirname(source) != canvas_dir)):
            return old_ref
    if raw:
        full = bpy.path.abspath(raw)
        if os.path.isfile(full) and canvas_dir:
            try:
                return os.path.relpath(full, canvas_dir).replace(chr(92), '/')
            except ValueError:
                return full.replace(chr(92), '/')
        if os.path.isfile(full):
            return os.path.abspath(full).replace('\\', '/')
    return old_ref if old_ref and name == str(previous.get('name', '')) else name

def canvas_web_image_bundle(image, canvas_dir):
    if image is None or not image.get('_canvas_web_url') or image.packed_file is None:
        return None
    from pathlib import Path
    folder = Path(canvas_dir)
    if folder.name.lower() == 'canvas' and folder.parent.name.lower() == 'bundled':
        folder = folder.parent.parent / 'Assets'
    folder = folder / 'canvas-web-images'
    data = image.packed_file.data
    name = canvas_web_image_filename(data)
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / name
    if not destination.is_file() or destination.read_bytes() != data:
        destination.write_bytes(data)
    return name, os.path.relpath(destination, canvas_dir).replace(chr(92), '/')


def canvas_bundle_button_image(source, canvas_dir):
    # Armory expects .files entries relative to Bundled/canvas that start with ../../.
    if (os.path.basename(canvas_dir).lower() != 'canvas'
            or os.path.basename(os.path.dirname(canvas_dir)).lower() != 'bundled'
            or not os.path.isfile(source)):
        return source
    import hashlib
    from pathlib import Path
    project = Path(canvas_dir).parent.parent
    image_dir = project / 'Assets' / 'canvas-button-images'
    input_file = Path(source)
    if input_file.parent == image_dir and input_file.name.startswith('canvas_button_'):
        return source
    data = input_file.read_bytes()
    name = 'canvas_button_' + hashlib.sha256(data).hexdigest()[:24] + input_file.suffix.lower()
    image_dir.mkdir(parents=True, exist_ok=True)
    destination = image_dir / name
    if not destination.exists() or destination.read_bytes() != data:
        destination.write_bytes(data)
    return str(destination)


def _canvas_atomic_write(path, contents):
    """Replace only after a complete successful write."""
    import tempfile
    folder = os.path.dirname(path)
    fd, temp = tempfile.mkstemp(prefix='.armory_', dir=folder)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(contents)
        if os.path.exists(path):
            import stat
            os.chmod(temp, stat.S_IMODE(os.stat(path).st_mode))
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def export_canvas_features(node, kind):
    data = {key: getattr(node, key) for key in CANVAS_ADDED_UI_PROPERTIES if node.is_property_set(key)}
    if canvas_is_layer(node):
        data = {'layer': True, 'layer_canvas_bounds': True, 'min_size': [0, 0]}
        if node.layer_scale_mode != 'NONE':
            data['layer_scaler'] = {prop: (list(getattr(node, prop)) if prop == 'layer_reference_size'
                                          else getattr(node, prop)) for prop in _LAYER_SCALER_FIELDS}
        return data
    gradients = {
        prop: [rgba_to_argb_int(getattr(node, prop)), rgba_to_argb_int(getattr(node, prop + '_end')),
               getattr(node, prop + '_angle'),
               _CANVAS_GRADIENT_TYPE_IDS.index(getattr(node, prop + '_gradient_type')),
               *getattr(node, prop + '_origin'), getattr(node, prop + '_distance'),
               getattr(node, prop + '_gradient_scale'),
               _CANVAS_GRADIENT_INTERPOLATIONS.index(getattr(node, prop + '_interpolation')),
               [[position, rgba_to_argb_int(color)] for position, color in canvas_gradient_extra_stops(node, prop)]]
        for prop in CANVAS_ELEMENT_COLOR_LABELS if getattr(node, prop + '_paint') == 'GRAD'
    }
    if gradients:
        data['gradients'] = gradients
    data['mouse_filter'] = node.mouse_filter
    if kind in {0, 18, 19} and node.game_data_key.strip():
        data['game_data_key'] = node.game_data_key.strip()
    if node.navigation_default:
        data['navigation_default'] = True
    if node.navigation_skip:
        data['navigation_skip'] = True
    if kind == 3 and node.container_ui == 'MODAL':
        data['navigation_modal'] = True
    for key in ('navigation_focus_event', 'navigation_blur_event', 'navigation_cancel_event'):
        value = getattr(node, key)
        if value:
            data[key] = value
    if node.mouse_filter == 'STOP':
        data['block_pointer_behind'] = True
    if node.dialog_role != 'NONE':
        data['dialog_role'] = node.dialog_role
    if canvas_has_window_title(node):
        data['explicit_window_title'] = True
        data['top_bar_height'] = node.top_bar_height
    if canvas_has_window_title(node) and node.use_top_bar_base:
        data['top_bar_base'] = rgba_to_argb_int(node.top_bar_base)
    if kind == 3 and node.container_ui == 'MODAL':
        data['modal_backdrop_enabled'] = node.modal_backdrop_enabled
        if node.use_modal_backdrop_color:
            data['modal_backdrop_color'] = rgba_to_argb_int(node.modal_backdrop_color)
    if node.children_locked:
        data['children_locked'] = True
    if node.is_property_set('corner_radii'):
        data['corner_radii'] = list(node.corner_radii)
    if node.text_background:
        data['text_background_color'] = rgba_to_argb_int(node.text_background_color)
    for suffix in CANVAS_FONT_STYLE_SUFFIX.values():
        prop = 'custom_font_' + suffix
        font = getattr(node, prop)
        if font is not None:
            data[prop] = font.name_full
    if node.is_property_set('tooltip_text_color'):
        data['tooltip_text_color'] = rgba_to_argb_int(node.tooltip_text_color)
    if node.tooltip_image:
        data['tooltip_image_name'] = node.tooltip_image.name_full
    if kind in CANVAS_DISABLED_TYPES:
        data['interactive_skin'] = True
    if kind == 6 and node.control_variant != 'SWITCH':
        data['check_initial'] = node.preview_checked
    elif kind == 7:
        data['radio_initial'] = node.preview_radio_selected
    elif kind == 8:
        title, options = canvas_combo_content(node)
        data.update(combo_title=title, combo_options=options, combo_initial=node.preview_combo_index)
        if node.use_combo_select_override:
            data['combo_select_color'] = rgba_to_argb_int(node.combo_select_color)
    elif kind == 9:
        data['slider_initial'] = node.preview_slider_value
        data['slider_style'] = node.slider_style
        data['interactible'] = node.interactible
    elif kind in {10, 20} and node.preview_input_text:
        data['input_initial'] = node.preview_input_text
    if tuple(node.pivot) != (.5, .5):
        data['pivot'] = list(node.pivot)
    if any(node.min_size) or any(node.max_size):
        data.update(min_size=list(node.min_size), max_size=list(node.max_size),
                    preferred_size=[node.get('width', 150), node.get('height', 48)])
    if kind in CANVAS_DISABLED_TYPES and node.disabled:
        data['disabled'] = True
    if kind in {18, 19}:
        data['progress_label'] = True
        if kind == 19:
            data['interactible'] = node.interactible
        data['progress_show_percentage'] = node.progress_show_percentage
        if kind == 18 and node.is_property_set('progress_covered_text_color'):
            data['progress_covered_text_color'] = rgba_to_argb_int(node.progress_covered_text_color)
    if kind == 7:
        data['radio_style'] = node.radio_style
    if kind == 0 and node.wrap_text:
        data.update(wrap=True, wrap_width=node.wrap_width, manual_multiline=node.multiline)
    if kind in CANVAS_RADIUS_TYPES and node.corner_radius:
        data['radius'] = node.corner_radius
    if kind in CANVAS_STYLE_TYPES and node.shadow_enabled:
        data.update(shadow=True, shadow_offset=list(node.shadow_offset),
                    shadow_color=rgba_to_argb_int(node.shadow_color))
    if (kind in TEXT_LAYOUT_TYPES or canvas_has_window_title(node)) and any(node.text_padding_vertical):
        data['text_padding_vertical'] = [canvas_layer_pixels(node, value) for value in node.text_padding_vertical]
    if node.limit_child_margin or any(node.child_margin):
        data.update(limit_child_margin=node.limit_child_margin,
                    child_margin=[canvas_layer_pixels(node, value) for value in node.child_margin])
    if any(node.layout_margin):
        data['layout_margin'] = [canvas_layer_pixels(node, value) for value in node.layout_margin]
    if kind in {0, 20}:
        for prop in _CANVAS_TEXT_SPACING:
            if getattr(node, prop):
                data[prop] = getattr(node, prop)
    if canvas_has_offset(node) or not node.offset_visual_only:
        data.update(offset_position=list(node.offset_position), offset_rotation=node.offset_rotation,
                    offset_scale=list(node.offset_scale_xy), offset_visual_only=node.offset_visual_only)
    if node.line_enabled:
        data.update(line=True, line_color=rgba_to_argb_int(node.line_color),
                    line_thickness=node.line_thickness, line_position=node.line_position)
    if node.mask_children:
        data.update(mask_children=True, scroll_axes=[False, False])
    if kind in LAYOUT_CONTAINER_TYPES and any(node.scroll_axes):
        data['scroll_content'] = list(node.scroll_content)
        data['scroll_axes'] = list(node.scroll_axes)
        data['scroll_bar_size'] = list(node.scroll_bar_size)
        for prop in ('scroll_bar_color', 'scroll_track_color'):
            if node.is_property_set(prop):
                data[prop] = rgba_to_argb_int(getattr(node, prop))
    if kind == 2 and node.control_variant != 'STEPPER':
        if resolve_asset_type(node.button_image_path) == 'IMAGE':
            data['button_image'] = os.path.basename(node.button_image_path.replace(chr(92), '/'))
        elif node.button_image is not None and node.button_image.get('_canvas_web_url'):
            data['button_image'] = os.path.basename(node.button_image.filepath)
    if kind == 1 and node.keep_aspect_ratio:
        data['keep_aspect_ratio'] = True
    if kind in {1, 2} and (node.slice_enabled or any(node.slice_borders)):
        data['slice_enabled'] = node.slice_enabled
        data['slice_saved'] = list(node.slice_borders)
    if node.slice_enabled and (kind == 1 or 'button_image' in data):
        data['slice'] = list(node.slice_borders)
    if kind == 2 and node.control_variant == 'STEPPER':
        data.update(variant='STEPPER', step_min=node.step_min, step_max=max(node.step_min, node.step_max),
                    step=node.step_amount, step_value=max(node.step_min, min(max(node.step_min, node.step_max), node.step_initial)))
    elif kind == 6 and node.control_variant == 'SWITCH':
        data.update(variant='SWITCH', switch_value=node.switch_initial)
    if data.get('variant') == 'STEPPER' and node.use_end_color:
        data['end_color'] = rgba_to_argb_int(node.end_color)
    return data


def import_canvas_features(node, data):
    if not isinstance(data, dict):
        return
    if data.get('variant') == 'STEPPER' and type(data.get('end_color')) is int:
        node.end_color = argb_int_to_rgba(data['end_color'])
        node.use_end_color = True
    if type(data.get('combo_select_color')) is int:
        node.combo_select_color = argb_int_to_rgba(data['combo_select_color'])
        node.use_combo_select_override = True
    options = data.get('combo_options')
    if isinstance(options, list) and all(isinstance(option, str) for option in options):
        if node.armory_type == '8' and 'combo_title' not in data:
            title, separator, legacy_options = node.text_content.partition('/- ')
            if separator and split_canvas_combo_options(legacy_options) == options:
                node.text_content = title.strip()
            elif split_canvas_combo_options(node.text_content) == options and len(options) > 1:
                node.text_content = ''
        if isinstance(data.get('combo_title'), str):
            node.text_content = data['combo_title']
        node.preview_combo_items = ' - '.join(options)
    if data.get('wrap') is True:
        node.multiline = data.get('manual_multiline') is True
    if type(data.get('text_background_color')) is int:
        node.text_background_color = argb_int_to_rgba(data['text_background_color'])
    for suffix in CANVAS_FONT_STYLE_SUFFIX.values():
        prop = 'custom_font_' + suffix
        if isinstance(data.get(prop), str):
            setattr(node, prop, bpy.data.fonts.get(data[prop]))
    if type(data.get('tooltip_text_color')) is int:
        node.tooltip_text_color = argb_int_to_rgba(data['tooltip_text_color'])
    if isinstance(data.get('tooltip_image_name'), str):
        node.tooltip_image = bpy.data.images.get(data['tooltip_image_name'])
    if data.get('children_locked') is True:
        node.children_locked = True
        node['_canvas_inherited_lock'] = True
    for key, prop in CANVAS_FEATURES.items():
        if key not in data:
            continue
        value = data[key]
        if key == 'offset_scale' and type(value) in {int, float}:
            value = (value, value)
        if key in {'shadow_color', 'line_color', 'scroll_bar_color', 'scroll_track_color', 'progress_covered_text_color'}:
            if type(value) is not int:
                continue
            value = argb_int_to_rgba(value)
        try:
            setattr(node, prop, value)
        except (TypeError, ValueError, OverflowError):
            continue
    if data.get('layer') is True:
        node['canvas_layer'] = True
        scaler = data.get('layer_scaler')
        if isinstance(scaler, dict):
            for prop in _LAYER_SCALER_FIELDS:
                if prop in scaler:
                    try:
                        setattr(node, prop, scaler[prop])
                    except (ValueError, TypeError, OverflowError):
                        pass
        if data.get('guide_layer') is True:
            node.guide_layer = True
        if data.get('layer_canvas_bounds') is True:
            node['_canvas_layer_bounds'] = True
    if data.get('keep_aspect_ratio') is True and node.armory_type == '1':
        node.keep_aspect_ratio = True
    gradients = data.get('gradients')
    if isinstance(gradients, dict):
        for prop, stops in gradients.items():
            if (prop in CANVAS_ELEMENT_COLOR_LABELS and isinstance(stops, list) and len(stops) in {3, 7, 10}
                    and type(stops[0]) is int and type(stops[1]) is int and type(stops[2]) in {int, float}
                    and math.isfinite(stops[2])):
                setattr(node, prop, argb_int_to_rgba(stops[0]))
                setattr(node, prop + '_end', argb_int_to_rgba(stops[1]))
                setattr(node, prop + '_angle', stops[2])
                if (len(stops) >= 7 and type(stops[3]) is int and 0 <= stops[3] < len(_CANVAS_GRADIENT_TYPE_IDS)
                        and all(type(value) in {float, int} and math.isfinite(value) for value in stops[4:7])):
                    setattr(node, prop + '_gradient_type', _CANVAS_GRADIENT_TYPE_IDS[stops[3]])
                    setattr(node, prop + '_origin', stops[4:6])
                    setattr(node, prop + '_distance', max(0, stops[6]))
                if len(stops) == 10:
                    scale, interp, extra = stops[7:10]
                    if type(scale) in {int, float} and math.isfinite(scale):
                        setattr(node, prop + '_gradient_scale', max(.01, scale))
                    if type(interp) is int and 0 <= interp < len(_CANVAS_GRADIENT_INTERPOLATIONS):
                        setattr(node, prop + '_interpolation', _CANVAS_GRADIENT_INTERPOLATIONS[interp])
                    if isinstance(extra, list):
                        valid = [(pair[0], argb_int_to_rgba(pair[1])) for pair in extra
                                 if isinstance(pair, list) and len(pair) == 2 and type(pair[0]) in {float, int}
                                 and math.isfinite(pair[0]) and type(pair[1]) is int][:_CANVAS_GRADIENT_EXTRA_STOPS]
                        for index, (position, color) in enumerate(valid):
                            position_prop, color_prop = canvas_gradient_stop_properties(prop, index)
                            setattr(node, position_prop, position)
                            setattr(node, color_prop, color)
                        setattr(node, prop + '_stop_count', len(valid))
                setattr(node, prop + '_paint', 'GRAD')
    node.block_pointer_behind = data.get('block_pointer_behind') is True
    for key in ('navigation_focus_event', 'navigation_blur_event', 'navigation_cancel_event'):
        value = data.get(key)
        if isinstance(value, str):
            setattr(node, key, value)
    if isinstance(data.get('game_data_key'), str):
        node.game_data_key = data['game_data_key']
    node.navigation_default = data.get('navigation_default') is True
    node.navigation_skip = data.get('navigation_skip') is True
    mouse_filter = data.get('mouse_filter')
    if isinstance(mouse_filter, str) and mouse_filter in {'PASS', 'STOP', 'IGNORE'}:
        node.mouse_filter = mouse_filter
    if data.get('dialog_role') in {'TITLE', 'MESSAGE'}:
        node.dialog_role = data['dialog_role']
    if type(data.get('top_bar_height')) is int:
        node.top_bar_height = max(1, data['top_bar_height'])
    if type(data.get('top_bar_base')) is int:
        node.top_bar_base = argb_int_to_rgba(data['top_bar_base'])
        node.use_top_bar_base = True
    if type(data.get('modal_backdrop_enabled')) is bool:
        node.modal_backdrop_enabled = data['modal_backdrop_enabled']
    if type(data.get('modal_backdrop_color')) is int:
        node.modal_backdrop_color = argb_int_to_rgba(data['modal_backdrop_color'])
        node.use_modal_backdrop_color = True


def canvas_step_value(node):
    value = simulation_value(node, 'step', node.get('_preview_step_value', node.step_initial))
    return max(node.step_min, min(max(node.step_min, node.step_max), value))


def ensure_canvas_element_ids(tree, ordered):
    # IDs are persistent node custom properties, independent of Outliner position.
    used = set()
    for node in ordered:
        ident = node.get('_armory_canvas_id')
        if type(ident) is int and ident in used:
            node.pop('_armory_canvas_original_element', None)
        if type(ident) is not int or ident < 0 or ident in used:
            ident = None
        if ident is not None:
            used.add(ident)
        else:
            node['_armory_canvas_id'] = -1
    next_id = max(max(used, default=-1) + 1, tree.get('_armory_canvas_next_id', 0))
    for node in ordered:
        if node['_armory_canvas_id'] == -1:
            while next_id in used:
                next_id += 1
            node['_armory_canvas_id'] = next_id
            used.add(next_id)
            next_id += 1
    tree['_armory_canvas_next_id'] = next_id
    return {node: int(node['_armory_canvas_id']) for node in ordered}


CANVAS_CONTRACT_VERSION = 1


def canvas_export_issues(tree, output_path):
    """Inspect authoring references before the runtime serializer drops them."""
    issues = []
    nodes = get_ordered_canvas_nodes(tree)
    node_names = {node.name for node in nodes}
    try:
        original = json.loads(tree.get('_armory_canvas_original', '{}'))
    except (ValueError, TypeError):
        original = {}
    imported_assets = original.get('assets') if isinstance(original, dict) else None
    assets = {entry['name']: entry for entry in imported_assets
              if isinstance(entry, dict) and isinstance(entry.get('name'), str)} if isinstance(imported_assets, list) else {}
    theme_names = {theme.get('NAME') for theme in canvas_theme_list(tree) if isinstance(theme.get('NAME'), str)}
    for node in nodes:
        if canvas_guide_layer(node) is not None:
            continue
        label = node.element_name or node.name
        for action, names, _ in canvas_click_behavior_groups(node):
            if action == 'NONE':
                continue
            names = [name for name in names if name]
            if not names:
                issues.append(f"{label}: {action} has no target")
            for name in names:
                if name not in node_names:
                    issues.append(f"{label}: {action} target {name!r} is missing")
        if node.armory_type == '2' and node.button_theme_variant and node.button_theme_variant not in theme_names:
            issues.append(f"{label}: theme variant {node.button_theme_variant!r} was not found")
        if node.visible_with_tab and canvas_content_tab(node) is None:
            issues.append(f"{label}: tab assignment is missing or invalid")
        if int(node.armory_type) == 1 and not (node.asset_name or get_canvas_image(node)):
            issues.append(f"{label}: image source is missing")
        if node.asset_name:
            name = canvas_runtime_asset_name(node)
            path = node.asset_path
            image = get_canvas_image(node) if int(node.armory_type) == 1 else None
            web_bundled = bool(image and image.get('_canvas_web_url') and image.packed_file)
            reference = _canvas_asset_ref(node, assets.get(name), os.path.dirname(output_path))
            if not (web_bundled or (path and os.path.isfile(bpy.path.abspath(path)))
                    or _canvas_resolve_asset(output_path, reference, name)):
                issues.append(f"{label}: asset {name!r} could not be resolved")
        if int(node.armory_type) in {0, 2, 3, 6, 7, 8, 9, 10, 11, 18, 19, 20}:
            fonts = canvas_custom_font_faces(node) if node.font_source == 'CUSTOM' else canvas_theme_font_faces(node)
            for font in dict.fromkeys(fonts):
                if font is None or font.filepath == '<builtin>':
                    continue
                if not font.filepath.lower().endswith('.ttf'):
                    issues.append(f"{label}: font {font.name!r} is unsupported by runtime bundling (expected .ttf)")
                elif not font.packed_file and not os.path.isfile(bpy.path.abspath(font.filepath, library=font.library)):
                    issues.append(f"{label}: font {font.name!r} could not be resolved")
        if node.button_image_path:
            image = node.button_image
            web_bundled = bool(image and image.get('_canvas_web_url') and image.packed_file)
            if not web_bundled and not os.path.isfile(bpy.path.abspath(node.button_image_path)):
                issues.append(f"{label}: button image could not be resolved")
        if node.slice_enabled and any(node.slice_borders):
            kind = int(node.armory_type)
            if kind not in {1, 2} or (kind == 2 and
                    (node.control_variant == 'STEPPER' or not node.button_image_path and not node.button_image)):
                issues.append(f"{label}: this control cannot export the configured 9-slice")
        unsupported_type = node.get('_canvas_unsupported_source_type')
        if unsupported_type is not None:
            issues.append(f"{label}: imported widget type {unsupported_type} is unsupported")
    return list(dict.fromkeys(issues))


def export_canvas_tree_to_json(tree, filepath, *, strict=False, issues_out=None):
    # JSON uses the authored canvas resolution even while a device is being previewed.
    key = tree.as_pointer() if tree is not None else None
    previous = _canvas_exports.get(key, False)
    _canvas_exports[key] = True
    try:
        return write_canvas_tree_to_json(tree, filepath, strict=strict, issues_out=issues_out)
    finally:
        if not previous:
            _canvas_exports.pop(key, None)


def write_canvas_tree_to_json(tree, filepath, *, strict=False, issues_out=None):
    if not tree or tree.bl_idname != 'ArmoryCanvasTreeType':
        return None
    out_path = bpy.path.abspath(filepath) if filepath else ''
    if not out_path or os.path.isdir(out_path):
        directory = out_path if out_path and os.path.isdir(out_path) else get_default_armory_asset_dir()
        out_path = os.path.join(directory, (tree.canvas_name or tree.name) + '.json')
    elif not out_path.lower().endswith('.json'):
        out_path += '.json'
    out_path = os.path.abspath(out_path)
    out_dir = os.path.dirname(out_path)
    issues = canvas_export_issues(tree, out_path)
    if issues_out is not None:
        issues_out.extend(issues)
    if issues and strict:
        raise ValueError("Canvas validation failed: " + "; ".join(issues))
    if issues:
        print("Armory Canvas export validation:\n" + "\n".join(issues))
    os.makedirs(out_dir, exist_ok=True)

    ordered = [item[0] for item in build_hierarchical_outliner_order(tree)]
    node_ids = ensure_canvas_element_ids(tree, ordered)
    guides = {node for node in node_ids if canvas_guide_layer(node) is not None}
    guide_ids = {node_ids[node] for node in guides} if not tree.export_guide_layers else set()
    node_ids = {node: ident for node, ident in node_ids.items() if ident not in guide_ids}

    # Keep imported JSON fields that the editor has no UI for.
    try:
        canvas = json.loads(tree.get('_armory_canvas_original', '{}'))
    except (TypeError, ValueError):
        canvas = {}
    if not isinstance(canvas, dict):
        canvas = {}
    original_assets = canvas.get('assets', [])
    original_assets = original_assets if isinstance(original_assets, list) else []
    by_name = {a.get('name'): a for a in original_assets if isinstance(a, dict) and a.get('name')}
    assets = [dict(a) for a in original_assets if isinstance(a, dict)]
    removed_guide_files = set()
    if guide_ids:
        guide_assets = set()
        other_assets = set()
        for element in canvas.get('elements', []):
            if not isinstance(element, dict):
                continue
            features = element.get('_editor_features')
            if not isinstance(features, dict):
                features = {}
            names = (element.get('asset'), features.get('button_image'), features.get('tooltip_image_asset'))
            (guide_assets if element.get('id') in guide_ids else other_assets).update(
                name for name in names if isinstance(name, str) and name)
        other_assets.update(canvas_runtime_asset_name(node) for node in node_ids)
        guide_only = guide_assets - other_assets
        removed_guide_files = {asset.get('file') for asset in assets
                               if asset.get('name') in guide_only and isinstance(asset.get('file'), str)}
        assets = [asset for asset in assets if asset.get('name') not in guide_only]
    asset_by_name = {a.get('name'): a for a in assets if a.get('name')}
    used_asset_ids = {a.get('id') for a in assets if type(a.get('id')) is int}
    next_asset_id = max(used_asset_ids, default=-1) + 1

    def export_reference(file):
        if os.path.isabs(file) and os.path.isfile(file):
            return _canvas_export_asset_path(file, out_dir)
        return file

    for asset in assets:
        if isinstance(asset.get('file'), str):
            asset['file'] = export_reference(asset['file'])

    def register_asset(name, file):
        nonlocal next_asset_id
        asset = asset_by_name.get(name)
        if asset is None:
            asset = {'name': name, 'id': next_asset_id}
            next_asset_id += 1
            assets.append(asset)
            asset_by_name[name] = asset
        asset['file'] = export_reference(file)

    elements = []
    for node in canvas_paint_order(tree):
        if node not in node_ids:
            continue
        ident = node_ids[node]
        parent = get_parent_node(node)
        parent_id = node_ids.get(parent)
        current = node.to_armory_dict(ident, parent_id)
        bundled_font = canvas_bundle_selected_font(node, out_dir)
        bundled_image = canvas_web_image_bundle(get_canvas_image(node), out_dir) if current['type'] == 1 else None
        if bundled_image:
            current['asset'] = bundled_image[0]
        if bundled_font:
            current['asset'] = bundled_font[0]
            current.setdefault('_editor_features', {})['font_source'] = node.font_source
        if node in guides:
            current['event'] = ''
            features = current.setdefault('_editor_features', {})
            features.pop('block_pointer_behind', None)
            features['mouse_filter'] = 'IGNORE'
            if canvas_is_layer(node):
                features['guide_layer'] = True
        elif not canvas_is_layer(node):
            rules = []
            for action, names, (title, message, event) in canvas_click_behavior_groups(node):
                targets = canvas_click_target_ids(tree, node_ids,
                                                  [name for name in names if tree.nodes.get(name) not in guides])
                if action == 'NONE' or not targets:
                    continue
                rule = {'action': action, 'target': targets[0]}
                if len(targets) > 1:
                    rule['additional_targets'] = targets[1:]
                if action == 'OPEN_DIALOG':
                    rule.update(title=title, message=message, event=event)
                rules.append(rule)
            if rules:
                features = current.setdefault('_editor_features', {})
                features['click'] = rules[0]
                if len(rules) > 1:
                    features['click_behaviors'] = rules[1:]
        tab = canvas_content_tab(node)
        tab_id = node_ids.get(tab)
        if tab_id is not None and node not in guides and tab not in guides:
            current.setdefault('_editor_features', {})['visible_with_tab_id'] = tab_id
        try:
            original = json.loads(node.get('_armory_canvas_original_element', '{}'))
        except (TypeError, ValueError):
            original = {}
        if not isinstance(original, dict):
            original = {}
        original.update(current)
        if '_editor_features' not in current and isinstance(original.get('_editor_features'), dict):
            original['_editor_features'].pop('click', None)
            original['_editor_features'].pop('click_behaviors', None)
        # Remove imported overrides if the corresponding node override is disabled.
        if not node.use_element_color and 'color' not in current:
            original.pop('color', None)
            if int(node.armory_type) == 0:
                original.pop('color_text', None)
        for key in ('color_text', 'color_hover', 'color_press'):
            if key not in current:
                original.pop(key, None)
        if not node.use_progress_color:
            original.pop('color_progress', None)
        # Size is only present for Fixed Size. Remove stale settings on re-export.
        for key in ('font_mode', 'font_size', 'text_offset', 'multiline', 'text_vertical_align'):
            if key not in current:
                original.pop(key, None)
        if '_editor_unscaled_geometry' not in current:
            original.pop('_editor_unscaled_geometry', None)
        if '_editor_responsive_layout' not in current:
            original.pop('_editor_responsive_layout', None)
        original.pop('font', None)
        for key in ('_editor_layout_manual', '_editor_layout_group', '_editor_layout_preferred_size', '_editor_layout_stretch'):
            if key not in current:
                original.pop(key, None)
        if '_editor_stretch' not in current:
            original.pop('_editor_stretch', None)
        if canvas_is_layer(node):
            for key in ('font_mode', 'font_size', 'color', 'color_text', 'color_hover', 'color_press', 'color_progress'):
                original.pop(key, None)
        if '_editor_features' not in current:
            original.pop('_editor_features', None)
        original['id'] = ident
        original['parent'] = parent_id
        original['children'] = []
        elements.append(original)
        if bundled_font or bundled_image:
            register_asset(*(bundled_font or bundled_image))
        elif current['asset']:
            name = current['asset']
            register_asset(name, _canvas_asset_ref(node, by_name.get(name), out_dir))
        features = current.get('_editor_features', {})
        button_web = (canvas_web_image_bundle(node.button_image, out_dir)
                      if current['type'] == 2 and node.control_variant != 'STEPPER' else None)
        tooltip_web = canvas_web_image_bundle(node.tooltip_image, out_dir)
        if button_web or tooltip_web:
            features = original.setdefault('_editor_features', features)
        if tooltip_web:
            features['tooltip_image_asset'] = tooltip_web[0]
            register_asset(*tooltip_web)
        if button_web:
            features['button_image'] = button_web[0]
            register_asset(*button_web)
        name = features.get('button_image')
        if name and not button_web:
            full = canvas_bundle_button_image(bpy.path.abspath(node.button_image_path), out_dir)
            name = os.path.basename(full)
            features['button_image'] = name
            register_asset(name, _canvas_export_asset_path(full, out_dir))
    referenced = {element.get('asset') for element in elements}
    stale_fonts = {asset.get('file') for asset in assets
                   if str(asset.get('name', '')).startswith('canvas_font_') and asset.get('name') not in referenced}
    assets = [asset for asset in assets if asset.get('file') not in stale_fonts]
    element_by_id = {e['id']: e for e in elements}
    for elem in elements:
        parent = element_by_id.get(elem['parent'])
        if parent is not None:
            parent['children'].append(elem['id'])

    width, height = canvas_oriented_size(tree)
    canvas.update({
        'name': tree.canvas_name, 'width': int(width),
        'height': int(height), 'theme': tree.theme_name,
        'visible': bool(tree.canvas_visible), 'elements': elements,
        'assets': assets,
        '_editor_contract': {
            'version': CANVAS_CONTRACT_VERSION,
            'runtime_extensions': [7, 2],
            'safe_area_percent': list(tree.safe_area_percent),
            'resolution_rotated': bool(tree.canvas_resolution_rotated),
            'responsive_portrait_max': tree.responsive_portrait_max,
            'responsive_landscape_min': tree.responsive_landscape_min,
            'menu_navigation': tree.menu_navigation,
        },
    })
    # The Armory exporter uses the Blender scene's render percentage.
    canvas.pop('_canvas_resolution_percentage', None)
    canvas.setdefault('x', 0)
    canvas.setdefault('y', 0)
    # Sidecar must contain raw file references, one per line, NOT JSON.
    refs = [str(a.get('file', '')) for a in assets if a.get('file')]
    # Preserve sidecar-only entries from the imported project.
    try:
        extra_refs = json.loads(tree.get('_armory_canvas_sidecar', '[]'))
        if isinstance(extra_refs, list):
            refs.extend(export_reference(v) for v in extra_refs if isinstance(v, str) and v and v not in stale_fonts and v not in removed_guide_files)
    except (ValueError, TypeError):
        pass
    refs = list(dict.fromkeys(refs))
    json_text = json.dumps(canvas, ensure_ascii=False, separators=(',', ':')) + '\n'
    _canvas_atomic_write(out_path, json_text)
    _canvas_atomic_write(os.path.splitext(out_path)[0] + '.files',
                         ''.join(ref + '\n' for ref in refs))
    theme_path = os.path.join(out_dir, '_themes.json')
    themes = [{**DEFAULT_LIGHT_THEME[0], **theme} for theme in canvas_theme_list(tree)]
    _canvas_atomic_write(theme_path, json.dumps(themes, ensure_ascii=False, indent=2) + '\n')
    tree['_armory_canvas_original'] = json_text
    tree['_armory_canvas_source_path'] = out_path
    tree['_armory_canvas_sidecar'] = json.dumps(refs)
    for node in ordered:
        if node.asset_name:
            node['_armory_imported_asset_path'] = node.asset_path
    tree.is_dirty = False
    return out_path

def import_canvas_json_to_tree(tree, filepath):
    if not tree or tree.bl_idname != 'ArmoryCanvasTreeType' or not filepath:
        return 0

    abs_path = os.path.abspath(bpy.path.abspath(filepath))
    with open(abs_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, dict) or not isinstance(data.get('elements', []), list):
        raise ValueError('Invalid Armory Canvas JSON: expected object with elements list')
    contract = data.get('_editor_contract', {})
    if (not isinstance(contract, dict) or type(contract.get('version', 0)) is not int
            or not 0 <= contract.get('version', 0) <= CANVAS_CONTRACT_VERSION):
        raise ValueError("Unsupported Armory Canvas export contract")
    tree['_armory_canvas_original'] = json.dumps(data, ensure_ascii=False)
    tree['_armory_canvas_source_path'] = abs_path
    sidecar_path = os.path.splitext(abs_path)[0] + '.files'
    tree['_armory_canvas_sidecar'] = json.dumps(_canvas_read_sidecar(sidecar_path))

    tree.nodes.clear()
    tree.links.clear()

    tree.canvas_name = str(data.get("name", "UI"))
    width, height = (max(64, int(data.get(axis, 1024))) for axis in ('width', 'height'))
    for prop in ('responsive_portrait_max', 'responsive_landscape_min'):
        value = contract.get(prop, 1.0)
        setattr(tree, prop, value if type(value) in (int, float) and math.isfinite(value) else 1.0)
    tree.canvas_resolution_rotated = contract.get('resolution_rotated') is True
    tree.canvas_width, tree.canvas_height = ((height, width) if tree.canvas_resolution_rotated else (width, height))
    tree.pop('_canvas_view_top', None)
    tree.theme_name = str(data.get("theme", "Default Light"))
    tree.canvas_visible = bool(data.get("visible", True))
    tree.menu_navigation = contract.get('menu_navigation') is True
    safe_area = contract.get('safe_area_percent')
    if (isinstance(safe_area, list) and len(safe_area) == 4
            and all(type(value) in {int, float} and 0 <= value <= 49 for value in safe_area)):
        tree.safe_area_percent = safe_area
    else:
        tree.property_unset('safe_area_percent')
    percentage = data.get('_canvas_resolution_percentage')
    if type(percentage) is int and 1 <= percentage <= 100:
        tree.canvas_resolution_scale = percentage
    theme_import_file(tree, os.path.join(os.path.dirname(abs_path), "_themes.json"))

    asset_file_map = {}
    for asset in data.get('assets', []):
        if isinstance(asset, dict) and asset.get('name'):
            asset_file_map[str(asset['name'])] = str(asset.get('file', ''))

    raw_elements = data.get("elements", [])
    outliner_elements = list(reversed(raw_elements))

    id_to_node = {}
    valid_aligns = {'0', '1', '2'}
    valid_anchors = {str(i) for i in range(9)}

    for z_idx, elem in enumerate(outliner_elements):
        features = elem.get('_editor_features')
        variant = features.get('button_theme_variant') if isinstance(features, dict) else None
        if elem.get('type') == 2 and isinstance(variant, str) and variant:
            resolved = features.get('button_variant_resolved')
            if isinstance(resolved, list):
                elem = {key: value for key, value in elem.items()
                        if key not in {'color', 'color_text', 'color_hover', 'color_press'} or key not in resolved}
        t_int = int(elem.get("type", 12))
        bl_idname = TYPE_TO_NODE_BL_IDNAME.get(t_int, 'ArmoryCanvasFilledRectNode')
        node = tree.nodes.new(type=bl_idname)
        if t_int not in TYPE_TO_NODE_BL_IDNAME:
            node['_canvas_unsupported_source_type'] = str(t_int)

        if type(elem.get('id')) is int and elem['id'] >= 0:
            node['_armory_canvas_id'] = elem['id']
        node['_armory_canvas_original_element'] = json.dumps(elem, ensure_ascii=False)
        if t_int == 2 and isinstance(variant, str):
            node.button_theme_variant = variant
        node.z_order = z_idx
        if str(t_int) in _CANVAS_ELEMENT_TYPE_IDS:
            node.armory_type = str(t_int)

        node.element_name = str(elem.get("name", node.bl_label))
        node.event_name = str(elem.get("event", ""))
        node.pos_x = int(elem.get("x", 0))
        node.pos_y = int(elem.get("y", 0))
        node.width = max(1, int(elem.get("width", 100)))
        node.height = max(1, int(elem.get("height", 40)))
        angle = float(elem.get("rotation", 0.0))
        node.rotation = angle if elem.get("_editor_rotation_unit") == "radians" else math.radians(angle)
        node.visible = bool(elem.get("visible", True))

        node.text_content = str(elem.get("text", ""))
        if t_int == 3 and not elem.get("text") and not (isinstance(elem.get("_editor_features"), dict) and elem["_editor_features"].get("explicit_window_title")):
            node.property_unset("text_content")
        if t_int in {10, 11, 20}:
            node.preview_input_text = node.text_content
        if t_int in TEXT_CAPABLE_TYPES or t_int == 3:
            mode = elem.get("font_mode")
            if mode in ('THEME', 'FIXED', 'HEIGHT'):
                node.font_mode = mode
            size = elem.get("font_size")
            if type(size) is int:
                node.font_size = max(4, min(256, size))
        if t_int == 0:
            node.multiline = elem.get("multiline", "\n" in normalize_text_lines(node.text_content)) is True
        if t_int in TEXT_LAYOUT_TYPES or t_int == 3:
            vertical = elem.get("text_vertical_align")
            if vertical in ('TOP', 'MIDDLE', 'BOTTOM'):
                node.text_vertical_align = vertical
            offset = elem.get("text_offset")
            if type(offset) is int:
                node.use_local_padding = True
                node.text_offset = max(0, min(256, offset))

        # Armory's element.asset is the resource name for BOTH images and fonts.
        # The asset table's file entry is relative to the canvas JSON directory.
        a_name = str(elem.get('asset') or elem.get('font') or '')
        ref = asset_file_map.get(a_name) or a_name
        resolved = _canvas_resolve_asset(abs_path, ref, a_name) if a_name else None
        if resolved:
            # Assigning the path loads the Blender asset and sets its display name.
            node.asset_path = resolved
        else:
            node.asset_path = ''
            node.asset_name = os.path.basename(ref.replace('\\', '/'))
            node.asset_type = resolve_asset_type(ref)
            if a_name:
                print('Armory Canvas: asset not found: %s (reference: %s, canvas: %s)' % (a_name, ref, abs_path))
        if a_name:
            node['_armory_imported_asset_name'] = a_name
            node['_armory_imported_display_name'] = node.asset_name
        node['_armory_imported_asset_path'] = node.asset_path

        node.progress_total = max(1, int(elem.get("progress_total", 100)))
        node.progress_at = max(0, min(node.progress_total, int(elem.get("progress_at", 0))))
        node.strength = max(0.1, float(elem.get("strength", 1.0)))

        align_str = str(elem.get("alignment", 0))
        node.alignment = align_str if align_str in valid_aligns else '0'

        anchor_str = str(elem.get("anchor", 0))
        node.anchor = anchor_str if anchor_str in valid_anchors else '0'

        col_val = elem.get("color")
        ct_val = elem.get("color_text")
        if col_val is not None:
            node.use_element_color = True
            node.element_color = argb_int_to_rgba(col_val)
        elif t_int == 0 and ct_val is not None:
            node.use_element_color = True
            node.element_color = argb_int_to_rgba(ct_val)
        else:
            node.use_element_color = False

        if t_int in {18, 19}:
            cp_val = elem.get("color_progress")
            if cp_val is not None:
                node.use_progress_color = True
                node.color_progress = argb_int_to_rgba(cp_val)
            else:
                node.use_progress_color = False

        if t_int in TEXT_OVERRIDE_TYPES or t_int == 3:
            for role in ('text', 'hover', 'press'):
                value = elem.get('color_' + role)
                setattr(node, f'use_{role}_override', value is not None)
                if value is not None:
                    setattr(node, 'color_' + role, argb_int_to_rgba(value))

        features = elem.get('_editor_features')
        if t_int == 7:
            node.radio_style = 'RECT'
            node.preview_radio_selected = False
        elif t_int == 6:
            node.preview_checked = False
        import_canvas_features(node, features)
        if t_int == 2 and isinstance(features, dict) and isinstance(features.get('button_image'), str):
            name = features['button_image']
            ref = asset_file_map.get(name) or name
            node.button_image_path = _canvas_resolve_asset(abs_path, ref, name) or ref
        if isinstance(features, dict) and isinstance(features.get('tooltip_image_asset'), str):
            name = features['tooltip_image_asset']
            local = _canvas_resolve_asset(abs_path, asset_file_map.get(name), name)
            if local:
                try:
                    node.tooltip_image = bpy.data.images.load(local, check_existing=True)
                except (OSError, RuntimeError):
                    pass

        group = elem.get('_editor_layout_group')
        if isinstance(group, dict):
            mode = group.get('mode')
            if mode in ('NONE', 'VERTICAL', 'HORIZONTAL', 'GRID'):
                node.radio_layout_mode = mode
            for key in ('grid_rows', 'grid_columns'):
                if type(group.get(key)) is int:
                    setattr(node, key, group[key])
            if type(group.get('spacing')) is int:
                node.radio_spacing = max(0, min(512, group['spacing']))
            padding = group.get('padding')
            if isinstance(padding, list) and len(padding) == 4 and all(type(v) is int for v in padding):
                node.layout_padding = [max(0, min(2147483647, v)) for v in padding]
            alignment = group.get('alignment')
            if isinstance(alignment, str) and alignment in valid_anchors:
                node.layout_child_alignment = alignment
            node.layout_proportional = group.get('proportional') is True
            node.layout_use_child_scale = group.get('use_child_scale') is True
            node.layout_reverse = group.get('reverse') is True
            node.radio_simulate = group.get('radio') is True
            node.ignore_parent_layout = group.get('ignore') is True
            for key, prop in (('control_size', 'layout_control_size'), ('force_expand', 'layout_force_expand')):
                flags = group.get(key)
                if isinstance(flags, list) and len(flags) == 2 and all(type(flag) is bool for flag in flags):
                    setattr(node, prop, flags)
        preferred = elem.get('_editor_layout_preferred_size')
        if preferred is None and isinstance(elem.get('_editor_features'), dict):
            preferred = elem['_editor_features'].get('preferred_size')
        if isinstance(preferred, list) and len(preferred) == 2 and all(type(v) is int and 1 <= v <= 2147483647 for v in preferred):
            node.width, node.height = preferred
        manual = elem.get('_editor_layout_manual')
        if isinstance(manual, list) and len(manual) == 3 and all(type(v) is int for v in manual):
            node.pos_x, node.pos_y = manual[:2]
            if str(manual[2]) in valid_anchors:
                node.anchor = str(manual[2])

        col_i = z_idx % 3
        row_i = z_idx // 3
        set_canvas_node_box_location(node, (float(tree.canvas_width) + 120.0 + col_i * 260.0,
                                            canvas_view_top(tree) - row_i * 420.0))

        elem_id = elem.get("id")
        if elem_id is not None:
            id_to_node[elem_id] = node

    for elem in outliner_elements:
        elem_id = elem.get("id")
        parent_id = elem.get("parent")
        if elem_id in id_to_node and parent_id is not None and parent_id in id_to_node:
            set_node_parent(tree, id_to_node[elem_id], id_to_node[parent_id])

    for elem in outliner_elements:
        node = id_to_node.get(elem.get("id"))
        features = elem.get('_editor_features')
        if node is not None and isinstance(features, dict):
            rule = features.get('click')
            if isinstance(rule, dict) and rule.get('action') in {'SHOW', 'HIDE', 'TOGGLE', 'OPEN_DIALOG', 'CONFIRM'}:
                target_id = rule.get('target')
                target = id_to_node.get(target_id) if type(target_id) is int else None
                if target is not None:
                    node.click_action = rule['action']
                    node.click_target = target.name
                    restore_canvas_additional_targets(node.click_additional_targets, rule.get('additional_targets'), id_to_node)
                    shown_id = rule.get('show_target')
                    shown = id_to_node.get(shown_id) if type(shown_id) is int else None
                    if node.click_action == 'HIDE' and shown is not None and shown != target:
                        node.click_show_target = shown.name
                    if node.click_action == 'OPEN_DIALOG':
                        for prop, key in (('dialog_title', 'title'), ('dialog_message', 'message'), ('dialog_event', 'event')):
                            value = rule.get(key)
                            if isinstance(value, str):
                                setattr(node, prop, value)
            if node.click_action != 'NONE' or node.click_show_target:
                migrate_canvas_click_behaviors(node)
            extras = features.get('click_behaviors')
            if isinstance(extras, list):
                restore_canvas_click_behaviors(node, extras, id_to_node)
            tab_id = features.get('visible_with_tab_id')
            tab = id_to_node.get(tab_id) if type(tab_id) is int else None
            if tab is not None:
                node.visible_with_tab = tab.name

    # Restore stretch only after all supporting parent links exist.
    for elem in outliner_elements:
        node = id_to_node.get(elem.get("id"))
        stretch = elem.get('_editor_layout_stretch', elem.get('_editor_stretch'))
        if node is None or not isinstance(stretch, dict):
            continue
        mode = STRETCH_VALUES.get(stretch.get('mode')) if isinstance(stretch.get('mode'), str) else None
        offsets = stretch.get('offsets')
        if mode and isinstance(offsets, list) and len(offsets) == 2 and all(type(v) is int for v in offsets):
            node['_stretch_mode'] = mode
            node['_stretch_width'], node['_stretch_height'] = offsets

    for elem in outliner_elements:
        node = id_to_node.get(elem.get('id'))
        if node is not None:
            restore_canvas_responsive(node, elem.get('_editor_responsive_layout'))
        design = elem.get('_editor_unscaled_geometry')
        if node is None or not isinstance(design, dict):
            continue
        for prop in ('pos_x', 'pos_y', 'width', 'height', '_stretch_width', '_stretch_height'):
            value = design.get(prop)
            if type(value) in {int, float} and math.isfinite(value):
                node[prop] = value
        if design.get('font_mode') in ('FIXED', 'HEIGHT', 'THEME'):
            node.font_mode = design['font_mode']
        if type(design.get('font_size')) is int:
            node.font_size = design['font_size']
        for prop in ('text_offset', 'use_local_padding', 'text_padding_vertical', 'layout_padding',
                     'layout_margin', 'child_margin', 'radio_spacing'):
            if prop in design:
                try:
                    setattr(node, prop, design[prop])
                except (TypeError, ValueError, OverflowError):
                    pass
    normalize_z_orders(tree)
    if outliner_elements:
        first_node = id_to_node.get(outliner_elements[0].get("id"))
        if first_node is None:
            first_node = get_ordered_canvas_nodes(tree)[0]
        for node in tree.nodes:
            node.select = (node == first_node)
        tree.nodes.active = first_node
        sync_active_element_index(tree, first_node)
    else:
        tree.active_element_index = 0
    tree.is_dirty = False
    migrate_canvas_layers(tree)
    return len(outliner_elements)

def auto_export_all_dirty_canvases(force=False):
    exported = []
    for ng in bpy.data.node_groups:
        if ng.bl_idname == 'ArmoryCanvasTreeType':
            if ng.auto_save_on_play and ng.export_filepath:
                if force or ng.is_dirty:
                    out = export_canvas_tree_to_json(ng, ng.export_filepath)
                    if out:
                        exported.append(out)
    return exported

@persistent
def on_blend_save_pre(filepath):
    # Linked editor texts have a disk target. Internal texts are saved by Blender.
    for script in bpy.data.texts:
        if not script.filepath or not script.is_dirty or script.is_modified:
            continue
        source = script.as_string()
        marker = source.startswith("# Armory Canvas Editor script\n")
        legacy = ("class ArmoryCanvasTree(NodeTree)" in source
                  and "def draw_armory_canvas_callback(" in source)
        if not (marker or legacy):
            continue
        blend_path = bpy.data.filepath or filepath
        path = bpy.path.abspath(script.filepath, start=os.path.dirname(blend_path) if blend_path else None)
        try:
            _canvas_atomic_write(path, source)
        except OSError as error:
            print(f"Armory Canvas: could not save script {path}: {error}")
    auto_export_all_dirty_canvases(force=True)

_canvas_pending_depsgraph_sync = set()


def sync_canvas_after_depsgraph():
    pending = set(_canvas_pending_depsgraph_sync)
    _canvas_pending_depsgraph_sync.clear()
    for tree in bpy.data.node_groups:
        if (not isinstance(tree, ArmoryCanvasTree) or tree.session_uid not in pending
                or not tree.is_editable):
            continue
        if not tree.is_dirty:
            tree.is_dirty = True
        sync_locked_group_selection(tree)
        active_node = tree.nodes.active
        if (canvas_node_boxes_hidden(tree) and isinstance(active_node, ArmoryCanvasNodeBase)
                and tuple(active_node.location) != _CANVAS_HIDDEN_NODE_LOCATION):
            sync_canvas_node_visibility(tree)
        sync_active_element_index(tree, active_node if active_node and active_node.select else None)
    return 0.0 if _canvas_pending_depsgraph_sync else None


@persistent
def on_depsgraph_update(scene, depsgraph):
    for update in depsgraph.updates:
        if isinstance(update.id, ArmoryCanvasTree):
            tree = update.id.original
            invalidate_canvas_geometry(tree)
            if tree.is_editable:
                _canvas_pending_depsgraph_sync.add(tree.session_uid)
    if _canvas_pending_depsgraph_sync and not bpy.app.timers.is_registered(sync_canvas_after_depsgraph):
        bpy.app.timers.register(sync_canvas_after_depsgraph)

# -------------------------------------------------------------------------
# 1. Custom Node Tree & Socket
# -------------------------------------------------------------------------
def invalidate_canvas_geometry(tree):
    key = tree.as_pointer()
    _canvas_geometry.pop(tree.session_uid, None)
    session = _canvas_simulations.get(key)
    if session is not None:
        session.pop('hit_index', None)


def invalidate_canvas_hierarchy(tree):
    _canvas_hierarchies.pop(tree.session_uid, None)
    invalidate_canvas_geometry(tree)


def update_preview_scroll(node, _context):
    invalidate_canvas_geometry(node.id_data)


def mark_canvas_order_dirty(node, context):
    invalidate_canvas_hierarchy(node.id_data)
    mark_tree_dirty(node, context)


@persistent
def reset_canvas_caches(*_args):
    _canvas_pending_depsgraph_sync.clear()
    if bpy.app.timers.is_registered(sync_canvas_after_depsgraph):
        bpy.app.timers.unregister(sync_canvas_after_depsgraph)
    _canvas_geometry.clear()
    _canvas_hierarchies.clear()
    _canvas_frame_samples.clear()
    _canvas_grid_batches.clear()
    _canvas_move_previews.clear()
    _canvas_transform_edits.clear()
    _canvas_pending_transforms.clear()
    for session in _canvas_simulations.values():
        session.pop('hit_index', None)
    canvas_text_dimensions.cache_clear()
    canvas_spaced_text.cache_clear()
    canvas_text_paragraphs.cache_clear()


def update_canvas_debug_fps(tree, context):
    _canvas_frame_samples.clear()
    if context and context.area:
        context.area.tag_redraw()


def mark_tree_dirty(self, context):
    if isinstance(self, ArmoryCanvasTree):
        invalidate_canvas_geometry(self)
        self.is_dirty = True
    elif hasattr(self, "id_data") and isinstance(self.id_data, ArmoryCanvasTree):
        invalidate_canvas_geometry(self.id_data)
        self.id_data.is_dirty = True

_CANVAS_HIDDEN_NODE_LOCATION = (90000.0, 90000.0)
_CANVAS_NODE_LOCATION_KEY = "_canvas_visible_node_location"


def canvas_node_box_location(node):
    location = node.get(_CANVAS_NODE_LOCATION_KEY)
    return Vector(location) if location is not None else node.location.copy()


def canvas_node_boxes_hidden(tree):
    return tree.hide_node_boxes or tree.as_pointer() in _canvas_simulations


def set_canvas_node_box_location(node, location):
    if canvas_node_boxes_hidden(node.id_data):
        node[_CANVAS_NODE_LOCATION_KEY] = tuple(location)
        if tuple(node.location) != _CANVAS_HIDDEN_NODE_LOCATION:
            node.location = _CANVAS_HIDDEN_NODE_LOCATION
    else:
        node.location = location


def sync_canvas_node_visibility(tree, *, restore=False):
    hide = not restore and canvas_node_boxes_hidden(tree)
    for node in tree.nodes:
        if not isinstance(node, ArmoryCanvasNodeBase):
            continue
        saved_location = node.get(_CANVAS_NODE_LOCATION_KEY)
        if hide:
            if saved_location is None:
                node[_CANVAS_NODE_LOCATION_KEY] = tuple(node.location)
            if tuple(node.location) != _CANVAS_HIDDEN_NODE_LOCATION:
                node.location = _CANVAS_HIDDEN_NODE_LOCATION
        elif saved_location is not None:
            node.location = tuple(saved_location)
            del node[_CANVAS_NODE_LOCATION_KEY]


def update_canvas_node_visibility(tree, context):
    sync_canvas_node_visibility(tree)
    if context.area:
        context.area.tag_redraw()


def apply_group_node_colors(self, context):
    if not isinstance(self, ArmoryCanvasTree):
        return
    group_map = {
        'BASIC':    self.node_color_basic,
        'BUTTONS':  self.node_color_buttons,
        'INPUTS':   self.node_color_inputs,
        'SHAPES':   self.node_color_shapes,
        'PROGRESS': self.node_color_progress,
    }
    for node in self.nodes:
        if isinstance(node, ArmoryCanvasNodeBase):
            grp = node.node_group_category
            if grp in group_map:
                node.use_custom_color = self.color_code_nodes
                node.color = tuple(group_map[grp])
    if context and context.area:
        context.area.tag_redraw()

def on_active_index_update(self, context):
    global _UPDATING_PARENT_UI
    if _UPDATING_PARENT_UI:
        return
    nodes = self.nodes
    index = self.active_element_index
    if 0 <= index < len(nodes):
        target = nodes[index]
        if not isinstance(target, ArmoryCanvasNodeBase):
            return
        group = locked_group_for(target)
        if group is not None:
            target = group
        if element_selection_locked(target):
            sync_active_element_index(self, nodes.active)
            return
        _UPDATING_PARENT_UI = True
        try:
            target.select = True
            nodes.active = target
        finally:
            _UPDATING_PARENT_UI = False
        if group is not None:
            sync_active_element_index(self, target)

        if context:
            for screen in bpy.data.screens:
                for area in screen.areas:
                    if area.type == 'NODE_EDITOR':
                        area.tag_redraw()

def get_parent_selector_candidates(ntree, source=None):
    if not ntree or getattr(ntree, "bl_idname", "") != 'ArmoryCanvasTreeType':
        return []

    active = source if source is not None else ntree.nodes.active
    if not isinstance(active, ArmoryCanvasNodeBase):
        return []

    candidates = []
    for node in get_ordered_canvas_nodes(ntree):
        if node == active or is_ancestor_of(active, node):
            continue
        candidates.append(node)
    return candidates

_canvas_parent_search_items = []


class NODE_OT_armory_canvas_search_parent(Operator):
    bl_idname = "node.armory_canvas_search_parent"
    bl_label = "Search Parent"
    bl_property = "choice"
    bl_options = {'INTERNAL', 'UNDO'}

    source: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    choice: EnumProperty(items=lambda self, context: _canvas_parent_search_items, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        source = tree.nodes.get(self.source) if tree is not None else None
        if not isinstance(source, ArmoryCanvasNodeBase):
            return {'CANCELLED'}
        candidates = sorted(get_parent_selector_candidates(tree, source),
                            key=lambda node: ((node.element_name or node.name).casefold(), node.name))
        _canvas_parent_search_items[:] = [('ROOT', "Canvas Root", "Remove parent", 0, 0)]
        for index, node in enumerate(candidates, start=1):
            parent = get_parent_node(node)
            label = node.element_name or node.name
            path = parent.element_name if parent else "Canvas Root"
            _canvas_parent_search_items.append(("NODE:" + node.name, f"{label} · {path}", "", 0, index))
        context.window_manager.invoke_search_popup(self)
        return {'FINISHED'}

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        source = tree.nodes.get(self.source) if tree is not None and tree.is_editable else None
        if not isinstance(source, ArmoryCanvasNodeBase):
            return {'CANCELLED'}
        choice = self.choice
        target = tree.nodes.get(choice[5:]) if choice.startswith('NODE:') else None
        if choice != 'ROOT' and target not in get_parent_selector_candidates(tree, source):
            return {'CANCELLED'}
        if not set_node_parent(tree, source, target):
            return {'CANCELLED'}
        mark_tree_dirty(tree, context)
        sync_active_element_index(tree, tree.nodes.active)
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


def get_parent_selector_items(self, context):
    items = [('NONE', "None (Canvas Root)", "No parent element", 0, 0)]
    ntree = self if getattr(self, "bl_idname", "") == 'ArmoryCanvasTreeType' else None
    if ntree is None:
        ntree = getattr(getattr(context, "space_data", None), "node_tree", None)

    for index, node in enumerate(get_parent_selector_candidates(ntree), start=1):
        items.append((node.name, node.element_name,
                      f"Parent to {node.element_name}", 0, index))
    return items

def get_parent_selector_value(self):
    active = self.nodes.active
    if not isinstance(active, ArmoryCanvasNodeBase):
        return 0
    parent = get_parent_node(active)
    if parent is None:
        return 0
    for index, candidate in enumerate(get_parent_selector_candidates(self), start=1):
        if candidate == parent:
            return index
    return 0

def set_parent_selector_value(self, value):
    active = self.nodes.active
    if not isinstance(active, ArmoryCanvasNodeBase):
        return
    candidates = get_parent_selector_candidates(self)
    target_parent = candidates[value - 1] if 1 <= value <= len(candidates) else None
    if set_node_parent(self, active, target_parent):
        self.is_dirty = True
        sync_active_element_index(self, active)
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == 'NODE_EDITOR':
                    area.tag_redraw()

CANVAS_SIZE_PRESETS = (
    ("Portrait", 1080, 1920),
    ("Landscape", 1920, 1080),
    ("Square", 1024, 1024),
    ("Custom", 0, 0),
)


def canvas_preset_file(*, create=False):
    folder = bpy.utils.user_resource('CONFIG', path='armory_canvas', create=create)
    if not folder:
        raise OSError("Blender's user configuration folder is unavailable")
    return os.path.join(folder, 'resolution_presets.json')


CANVAS_PRESET_CATEGORIES = ('Mobile', 'Tablet', 'Desktop')


def canvas_preset_category(width, height):
    ratio = min(width, height) / max(width, height)
    if height > width and ratio < 0.65:
        return 'Mobile'
    return 'Tablet' if ratio >= 0.65 else 'Desktop'


def read_external_canvas_presets(reserved_names):
    try:
        with open(canvas_preset_file(), encoding='utf-8-sig') as stream:
            entries = json.load(stream)
    except FileNotFoundError:
        return [], False
    except (OSError, ValueError):
        return [], True

    if not isinstance(entries, list):
        return [], True
    presets = []
    invalid_entry = False
    seen = set(reserved_names)
    for entry in entries:
        if not isinstance(entry, dict):
            invalid_entry = True
            continue
        name, width, height = (entry.get(key) for key in ('name', 'width', 'height'))
        if (not isinstance(name, str) or not name.strip()
                or not all(type(size) is int and 64 <= size <= 2147483647 for size in (width, height))):
            invalid_entry = True
            continue
        name = name.strip()
        key = name.casefold()
        if key in seen:
            invalid_entry = True
            continue
        seen.add(key)
        category = entry.get('category')
        category = category.strip().title() if isinstance(category, str) else ''
        if category not in CANVAS_PRESET_CATEGORIES:
            category = canvas_preset_category(width, height)
        presets.append((name, width, height, category))
    return presets, invalid_entry


class ArmoryCanvasSizePreset(PropertyGroup):
    rotated: BoolProperty(default=False)
    width: IntProperty(default=1024, min=64)
    height: IntProperty(default=1024, min=64)


def canvas_oriented_size(tree):
    width, height = tree.canvas_width, tree.canvas_height
    return (height, width) if tree.canvas_resolution_rotated else (width, height)


_canvas_exports = {}


def canvas_preview_resolution(tree):
    key = tree.as_pointer()
    session = _canvas_simulations.get(key)
    if session and key not in _canvas_exports:
        return session['resolution']
    return canvas_oriented_size(tree)


def canvas_preview_size(tree):
    percentage = tree.canvas_resolution_scale
    return tuple(
        max(1, (size * percentage + 50) // 100)
        for size in canvas_preview_resolution(tree)
    )


def sync_armory_render_scale(tree, context):
    scene = getattr(context, 'scene', None)
    if scene is None:
        return

    owner_key = '_armory_canvas_render_scale_owner'
    previous_key = '_armory_canvas_render_scale_previous'
    applied_key = '_armory_canvas_render_scale_applied'
    owner = scene.get(owner_key)
    render = scene.render
    fields = ('resolution_x', 'resolution_y', 'resolution_percentage')
    current = tuple(getattr(render, field) for field in fields)
    previous = scene.get(previous_key, current)
    applied = scene.get(applied_key, current)
    # Upgrade the former percentage-only snapshot without losing its original value.
    if isinstance(previous, int) and isinstance(applied, int):
        previous = (*current[:2], previous)
        applied = (*current[:2], applied)

    if tree.apply_resolution_scale_to_armory:
        scene[previous_key] = [
            old if owner is not None and actual == last else actual
            for actual, old, last in zip(current, previous, applied)
        ]
        scene[owner_key] = tree
        requested = (*canvas_oriented_size(tree), tree.canvas_resolution_scale)
        for field, value in zip(fields, requested):
            setattr(render, field, value)
        scene[applied_key] = [getattr(render, field) for field in fields]
    elif owner == tree:
        for field, actual, old, last in zip(fields, current, previous, applied):
            if actual == last:
                setattr(render, field, old)
        for key in (owner_key, previous_key, applied_key):
            scene.pop(key, None)


def redraw_canvas_resolution(tree, context):
    invalidate_canvas_geometry(tree)
    if tree.apply_resolution_scale_to_armory:
        sync_armory_render_scale(tree, context)
    if context and context.area:
        context.area.tag_redraw()


def update_canvas_dimensions(tree, context):
    mark_tree_dirty(tree, context)
    redraw_canvas_resolution(tree, context)


def canvas_view_top(tree):
    return float(tree.get('_canvas_view_top', tree.canvas_height))


def set_canvas_height(tree, height):
    if '_canvas_view_top' not in tree:
        tree['_canvas_view_top'] = tree.canvas_height
    tree['canvas_height'] = height


_CANVAS_DISPLAY_ITEMS = (
    ('STYLED', "Styled", "Draw the complete canvas styling", 0),
    ('FILTERED', "Filtered", "Draw using the settings under View Filters", 1),
    ('BOXES', "Boxes", "Draw solid bounding boxes in each element’s main color", 2),
    ('WIRE', "Wireframe", "Draw outlines for all elements", 3),
    ('FILTERED_WIRE', "Filtered Wireframe", "Use the category filters for wireframe outlines", 4),
)
_CANVAS_FILTER_PROPS = ('view_shapes', 'view_images', 'view_text',
                        'view_gradients', 'view_shadows', 'view_rounded')
_CANVAS_WIRE_MODES = {'WIRE', 'FILTERED_WIRE'}


def get_canvas_display_mode(tree):
    stored = tree.get('_canvas_display_mode')
    if stored is not None:
        return stored
    filtered = any(not getattr(tree, prop) for prop in _CANVAS_FILTER_PROPS)
    if tree.get('view_wireframe', False):
        return 4 if filtered or tree.get('view_boxes_only', False) else 3
    if tree.get('view_boxes_only', False):
        return 2
    return int(filtered)


def get_canvas_drag_display(tree):
    stored = tree.get('_canvas_drag_display')
    if stored is not None:
        return stored
    wire = tree.get('move_use_wireframe', True)
    filtered = tree.get('move_use_view_filters', False)
    if wire:
        return 4 if filtered else 3
    if filtered:
        return 2 if tree.get('view_boxes_only', False) else 1
    return 0


def canvas_effective_display(tree, *, moving=False):
    if tree.as_pointer() in _canvas_simulations:
        return 'STYLED'
    if moving and tree.drag_display_mode != 'SAME':
        return tree.drag_display_mode
    return tree.canvas_display_mode


class ArmoryCanvasTree(NodeTree):
    hierarchy_filter: EnumProperty(name="Show", items=[
        ('LAYERS', "Layers", "Show canvas layers"),
        ('LEVELS', "Levels", "Show parent branches and filter their nesting depth"),
        ('ELEMENTS', "Elements", "Show the complete hierarchy or filter by element type"),
    ], default='ELEMENTS')
    hierarchy_level: IntProperty(name="Max Level", description="Zero shows every level", min=0, default=0)
    hierarchy_element_type: EnumProperty(name="Element Type", items=[
        ('ALL', "All Elements", "Show every element"),
        *((str(key), label, "") for key, label in (
            (0, "Text"), (1, "Image"), (2, "Button"), (3, "Group"), (6, "Check"), (7, "Radio"),
            (8, "Combo Box"), (9, "Slider"), (10, "Text Input"), (11, "Key Capture"), (13, "Rectangle"),
            (15, "Circle"), (17, "Triangle"), (18, "Progress Bar"), (19, "Circular Progress"), (20, "Text Area"))),
    ], default='ALL')

    bl_idname = 'ArmoryCanvasTreeType'
    bl_label = 'Armory Canvas Editor'
    bl_icon = 'UV'

    def update(self):
        invalidate_canvas_hierarchy(self)

    canvas_name: StringProperty(name="Name", default="UI", update=mark_tree_dirty)
    canvas_width: IntProperty(name="Width", default=1024, min=64, update=update_canvas_dimensions)
    canvas_height: IntProperty(
        name="Height", default=1024, min=64,
        get=lambda tree: tree.get('canvas_height', 1024), set=set_canvas_height,
        update=update_canvas_dimensions,
    )
    canvas_resolution_rotated: BoolProperty(
        name="Rotate Resolution 90°",
        description="Swap the preview width and height to simulate a device turning",
        default=False, update=redraw_canvas_resolution,
    )
    menu_navigation: BoolProperty(name="Menu Navigation", default=False, update=mark_tree_dirty)
    show_artboard_action_links: BoolProperty(name="Element Action Lines", default=True)
    show_artboard_screen_links: BoolProperty(name="Screen Connection Lines", default=False)
    show_layer_artboards: BoolProperty(
        name="Layer Artboards (Experimental)",
        description="Show a read-only layer overview below the canvas in Edit mode",
        default=False)
    show_safe_area: BoolProperty(name="Safe Area Guide", default=False)
    safe_area_percent: FloatVectorProperty(
        name="Safe Area Insets (%)", size=4, min=0, max=49,
        default=(5, 5, 5, 5), update=mark_tree_dirty)
    canvas_resolution_scale: IntProperty(
        name="Scale",
        description="Preview the canvas at a percentage of its full resolution",
        default=100, min=1, max=100, subtype='PERCENTAGE',
        update=redraw_canvas_resolution,
    )
    apply_resolution_scale_to_armory: BoolProperty(
        name="Apply Resolution in Armory",
        description="Sync width, height, orientation and scale to the scene render settings that Armory reads",
        default=False, update=sync_armory_render_scale,
    )
    canvas_size_presets: CollectionProperty(type=ArmoryCanvasSizePreset)
    canvas_quick_presets: CollectionProperty(type=ArmoryCanvasSizePreset)
    canvas_quick_preset_index: IntProperty(default=-1, min=-1)
    export_guide_layers: BoolProperty(
        name="Export Guide Layers", description="Include Guide layers and their children as visual references",
        default=False, update=mark_tree_dirty,
    )
    theme_name: StringProperty(name="Theme", default="Default Light", update=mark_tree_dirty)
    theme_font_regular: PointerProperty(type=bpy.types.VectorFont, update=theme_font_update("theme_font_regular", "FONT_PATH"))
    theme_font_bold: PointerProperty(type=bpy.types.VectorFont, update=theme_font_update("theme_font_bold", "FONT_BOLD_PATH"))
    theme_font_italic: PointerProperty(type=bpy.types.VectorFont, update=theme_font_update("theme_font_italic", "FONT_ITALIC_PATH"))
    theme_font_bold_italic: PointerProperty(type=bpy.types.VectorFont, update=theme_font_update("theme_font_bold_italic", "FONT_BOLD_ITALIC_PATH"))
    theme_font_size: IntProperty(name='FONT_SIZE', default=26, min=4, max=256, update=theme_font_size_update)
    theme_text_offset: IntProperty(name='TEXT_OFFSET', default=16, min=0, max=256, update=theme_text_offset_update)
    theme_json: StringProperty(name="Zui Themes JSON", default=json.dumps(DEFAULT_LIGHT_THEME))
    theme_edit_name: StringProperty(name="Theme Name", default="Default Light")
    theme_text_col: FloatVectorProperty(name="TEXT_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['TEXT_COL']), min=0.0, max=1.0, update=make_theme_color_update('TEXT_COL'))
    theme_button_col: FloatVectorProperty(name="BUTTON_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['BUTTON_COL']), min=0.0, max=1.0, update=make_theme_color_update('BUTTON_COL'))
    theme_button_text_col: FloatVectorProperty(name="BUTTON_TEXT_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['BUTTON_TEXT_COL']), min=0.0, max=1.0, update=make_theme_color_update('BUTTON_TEXT_COL'))
    theme_button_hover_col: FloatVectorProperty(name="BUTTON_HOVER_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['BUTTON_HOVER_COL']), min=0.0, max=1.0, update=make_theme_color_update('BUTTON_HOVER_COL'))
    theme_disabled_col: FloatVectorProperty(name="Disabled", subtype='COLOR', size=4,
        default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['DISABLED_COL']), min=0, max=1,
        update=make_theme_color_update('DISABLED_COL'))
    theme_disabled_text_col: FloatVectorProperty(
        name="Disabled Text", subtype='COLOR', size=4,
        default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['DISABLED_TEXT_COL']), min=0, max=1,
        update=make_theme_color_update('DISABLED_TEXT_COL'),
    )
    theme_context_col: FloatVectorProperty(name='CONTEXT_COL', subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['CONTEXT_COL']), min=0.0, max=1.0, update=make_theme_color_update('CONTEXT_COL'))
    theme_button_pressed_col: FloatVectorProperty(name='BUTTON_PRESSED_COL', subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['BUTTON_PRESSED_COL']), min=0.0, max=1.0, update=make_theme_color_update('BUTTON_PRESSED_COL'))
    theme_accent_col: FloatVectorProperty(name="ACCENT_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['ACCENT_COL']), min=0.0, max=1.0, update=make_theme_color_update('ACCENT_COL'))
    theme_accent_hover_col: FloatVectorProperty(name="ACCENT_HOVER_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['ACCENT_HOVER_COL']), min=0.0, max=1.0, update=make_theme_color_update('ACCENT_HOVER_COL'))
    theme_accent_select_col: FloatVectorProperty(name="ACCENT_SELECT_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['ACCENT_SELECT_COL']), min=0.0, max=1.0, update=make_theme_color_update('ACCENT_SELECT_COL'))
    theme_panel_bg_col: FloatVectorProperty(name="PANEL_BG_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['PANEL_BG_COL']), min=0.0, max=1.0, update=make_theme_color_update('PANEL_BG_COL'))
    theme_window_bg_col: FloatVectorProperty(name="WINDOW_BG_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['WINDOW_BG_COL']), min=0.0, max=1.0, update=make_theme_color_update('WINDOW_BG_COL'))
    theme_label_col: FloatVectorProperty(name="LABEL_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['LABEL_COL']), min=0.0, max=1.0, update=make_theme_color_update('LABEL_COL'))
    theme_separator_col: FloatVectorProperty(name="SEPARATOR_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['SEPARATOR_COL']), min=0.0, max=1.0, update=make_theme_color_update('SEPARATOR_COL'))
    theme_highlight_col: FloatVectorProperty(name="HIGHLIGHT_COL", subtype='COLOR', size=4, default=argb_int_to_rgba(DEFAULT_LIGHT_THEME[0]['HIGHLIGHT_COL']), min=0.0, max=1.0, update=make_theme_color_update('HIGHLIGHT_COL'))

    canvas_visible: BoolProperty(
        name="Canvas Visible",
        description="Root visibility of the Canvas in Armory (must be enabled to render in Armory2D)",
        default=True,
        update=mark_tree_dirty
    )

    canvas_bg_color: FloatVectorProperty(
        name="Canvas Area Color",
        subtype='COLOR',
        size=4,
        default=(0.6667, 0.6667, 0.6667, 0.2),
        min=0.0, max=1.0
    )
    canvas_border_color: FloatVectorProperty(
        name="Border Line Color",
        subtype='COLOR',
        size=4,
        default=(0.8745, 0.8745, 0.8745, 1.0),
        min=0.0, max=1.0
    )

    proportional_gizmo_scale: BoolProperty(name="Proportional Scale", default=False)
    show_canvas_overlay: BoolProperty(name="Show Visual Canvas", default=True)
    show_element_names: BoolProperty(
        name="Names",
        description="Show the name above the active selected element",
        default=True,
    )
    smart_snap: BoolProperty(name="Smart Alignment", description="Snap to nearby sibling, parent and canvas edges or centers", default=True)
    smart_snap_distance: IntProperty(name="Guide Distance", description="Magnet radius in screen pixels", default=8, min=2, max=32)
    snap_scale: BoolProperty(name="Snap Scale", description="Snap element dimensions to the grid size", default=False)
    snap_rotation: BoolProperty(name="Snap Rotation", default=True)
    rotation_snap_degrees: FloatProperty(name="Rotation Step (°)", default=15.0, min=0.1, max=360.0)
    selected_outline_only: BoolProperty(name="Outline Selected", default=False)
    selected_outline_color: FloatVectorProperty(name="Outline Selected Color", subtype='COLOR', size=4,
        min=0, max=1, default=(1.0, .55, 0.0, 1.0))
    canvas_display_mode: EnumProperty(name="Viewport", items=_CANVAS_DISPLAY_ITEMS,
        get=get_canvas_display_mode, set=lambda tree, value: tree.__setitem__('_canvas_display_mode', value))
    drag_display_mode: EnumProperty(name="Edit",
        items=(('SAME', "Same as Viewport", "Keep the current viewport display during move, scale and rotate", 5), *_CANVAS_DISPLAY_ITEMS),
        get=get_canvas_drag_display, set=lambda tree, value: tree.__setitem__('_canvas_drag_display', value))
    view_placeholders: BoolProperty(name="Placeholders", default=True,
        description="Replace filtered shapes, images and text elements with solid bounding boxes")
    wireframe_color_mode: EnumProperty(name="Wireframe Color", items=[
        ('ELEMENT', "Element Main Color", "Use each element’s main color"),
        ('CONSTANT', "Constant Color", "Use one color for all outlines"),
    ], default='CONSTANT', update=mark_tree_dirty)
    wireframe_color: FloatVectorProperty(name="Constant Wireframe Color", subtype='COLOR',
        size=4, min=0, max=1, default=(.50, .57, .65, .85), update=mark_tree_dirty)
    responsive_portrait_max: FloatProperty(name="Portrait Max", default=1.0, min=.01, max=1.0, precision=3,
        description="Maximum width divided by height for Portrait. An exactly square canvas uses Base",
        update=mark_tree_dirty)
    responsive_landscape_min: FloatProperty(name="Landscape Min", default=1.0, min=1.0, max=100, precision=3,
        description="Minimum width divided by height for Landscape. An exactly square canvas uses Base",
        update=mark_tree_dirty)
    edit_only_selected: BoolProperty(name="Only Selected",
        description="Apply the edit display mode only to selected elements")
    edit_update_on_finish: BoolProperty(name="On Finish",
        description="Preview move, scale and rotate in the Edit display, then save the transform on confirmation")
    view_shapes: BoolProperty(name="Shapes", default=True)
    view_images: BoolProperty(name="Images", default=True)
    view_text: BoolProperty(name="Text", default=True)
    view_gradients: BoolProperty(name="Gradients", default=True)
    view_shadows: BoolProperty(name="Shadows", default=True)
    view_rounded: BoolProperty(name="Rounded Corners", default=True)
    show_gizmos: BoolProperty(name="Show Viewport Gizmos", default=True)
    show_viewport_fps: BoolProperty(
        name="FPS",
        description="Show the Canvas viewport redraw rate during interaction",
        default=False, options={'SKIP_SAVE'}, update=update_canvas_debug_fps,
    )

    hide_node_boxes: BoolProperty(
        name="Nodes Hidden",
        description="Keep Blender node boxes off the canvas viewport",
        default=True, update=update_canvas_node_visibility,
    )
    color_code_nodes: BoolProperty(
        name="Nodes Groups",
        description="Apply group header colors to nodes in the Node Editor",
        default=False,
        update=apply_group_node_colors
    )
    node_color_basic: FloatVectorProperty(
        name="Basic", subtype='COLOR', size=3,
        default=NODE_GROUP_DEFAULTS['BASIC'], min=0.0, max=1.0,
        update=apply_group_node_colors
    )
    node_color_buttons: FloatVectorProperty(
        name="Buttons", subtype='COLOR', size=3,
        default=NODE_GROUP_DEFAULTS['BUTTONS'], min=0.0, max=1.0,
        update=apply_group_node_colors
    )
    node_color_inputs: FloatVectorProperty(
        name="Inputs", subtype='COLOR', size=3,
        default=NODE_GROUP_DEFAULTS['INPUTS'], min=0.0, max=1.0,
        update=apply_group_node_colors
    )
    node_color_shapes: FloatVectorProperty(
        name="Shapes", subtype='COLOR', size=3,
        default=NODE_GROUP_DEFAULTS['SHAPES'], min=0.0, max=1.0,
        update=apply_group_node_colors
    )
    node_color_progress: FloatVectorProperty(
        name="Progress Bars", subtype='COLOR', size=3,
        default=NODE_GROUP_DEFAULTS['PROGRESS'], min=0.0, max=1.0,
        update=apply_group_node_colors
    )

    show_grid: BoolProperty(name="Show Grid", default=True)
    extend_grid: BoolProperty(
        name="Extend Beyond Canvas",
        description="Extrapolate grid lines across the entire Node Editor viewport",
        default=False
    )
    snap_to_grid: BoolProperty(name="Snap to Grid", default=True)
    grid_subdivide: BoolProperty(name="Subdivide", default=False)
    grid_subdivisions: IntProperty(name="Subdivisions", default=2, min=2, max=16)
    grid_sub_color: FloatVectorProperty(name="Sub Color", subtype='COLOR', size=4,
                                       default=(.5, .5, .5, .08), min=0, max=1)
    grid_size: IntProperty(name="Grid Size (px)", default=20, min=2, max=256)
    grid_color: FloatVectorProperty(
        name="Grid Color",
        subtype='COLOR',
        size=4,
        default=(0.5, 0.5, 0.5, 0.16),
        min=0.0, max=1.0
    )

    active_element_index: IntProperty(
        name="Active Element Index",
        default=0,
        update=on_active_index_update
    )

    parent_selector: EnumProperty(
        name="Parent",
        description="Assign a valid parent to the active element",
        items=get_parent_selector_items,
        get=get_parent_selector_value,
        set=set_parent_selector_value
    )

    export_filepath: StringProperty(
        name="Saved JSON Path",
        description="Last saved/loaded path for this canvas JSON",
        subtype='FILE_PATH',
        default=""
    )
    auto_save_on_play: BoolProperty(
        name="Auto-Save Canvas JSON",
        description="Refresh the saved canvas JSON when saving this Blender file",
        default=True
    )
    is_dirty: BoolProperty(name="Unsaved Changes", default=False)

class ArmoryCanvasSocket(NodeSocket):
    bl_idname = 'ArmoryCanvasSocketType'
    bl_label = 'UI Element Socket'

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    def draw_color(self, context, node):
        return (0.2, 0.7, 1.0, 1.0)

# -------------------------------------------------------------------------
# 2. Base Node & All Armory2D Element Types (Unified Asset & Top Sockets)
# -------------------------------------------------------------------------
ELEMENT_TYPE_ITEMS = [
    ('3',  "Group (3)", ""),
    ('0',  "Text (0)", ""),
    ('1',  "Image (1)", ""),
    ('2',  "Button (2)", ""),
    ('6',  "Check (6)", ""),
    ('7',  "Radio (7)", ""),
    ('10', "Text Input (10)", ""),
    ('20', "Text Area (20)", ""),
    ('11', "Key Capture (11)", ""),
    ('8',  "Combo Box (8)", ""),
    ('9',  "Slider (9)", ""),
    ('13', "Rect (13)", ""),
    ('12', "Fill Rect (12)", ""),
    ('15', "Circle (15)", ""),
    ('14', "Fill Circle (14)", ""),
    ('17', "Triangle (17)", ""),
    ('16', "Fill Triangle (16)", ""),
    ('18', "Progress Bar (18)", ""),
    ('19', "Circular Progress (19)", ""),
]

_CANVAS_ELEMENT_TYPE_IDS = frozenset(item[0] for item in ELEMENT_TYPE_ITEMS)

VISIBLE_ELEMENT_TYPE_ITEMS = [
    (key, label.split(" (")[0], description, int(key))
    for key, label, description in ELEMENT_TYPE_ITEMS if int(key) not in CANVAS_OUTLINE_SHAPES
]


def canvas_visible_element_types(node, context):
    if node.armory_type == '18':
        return VISIBLE_ELEMENT_TYPE_ITEMS
    return _CANVAS_ACTIVE_ELEMENT_TYPES


_CANVAS_ACTIVE_ELEMENT_TYPES = [item for item in VISIBLE_ELEMENT_TYPE_ITEMS if item[0] != '18']


def canvas_set_visible_type(node, kind):
    if kind != canvas_shape_type(int(node.armory_type)):
        node.property_unset('shape_fill')
        node.armory_type = str(kind)


TEXT_CAPABLE_TYPES = {0, 2, 6, 7, 8, 9, 10, 11, 18, 19, 20}
TEXT_LAYOUT_TYPES = {0, 2, 6, 7, 9, 10, 11, 18, 19, 20}
TEXT_OVERRIDE_TYPES = {2, 6, 7, 8, 9, 10, 11, 18, 19, 20}
TEXT_HOVER_TYPES = TEXT_OVERRIDE_TYPES - {18, 19, 20}
INPUT_OUTLINE_TYPES = {10, 11, 20}
_BLF_FONT_CACHE = {}

CANVAS_FONT_STYLE_SUFFIX = {'REGULAR': 'regular', 'BOLD': 'bold', 'ITALIC': 'italic',
                            'BOLD_ITALIC': 'bold_italic'}


def canvas_theme_font_faces(node):
    tree = node.id_data
    return getattr(tree, 'theme_font_' + CANVAS_FONT_STYLE_SUFFIX[node.font_style]), tree.theme_font_regular


def canvas_custom_font_faces(node):
    return getattr(node, 'custom_font_' + CANVAS_FONT_STYLE_SUFFIX[node.font_style]), node.custom_font_regular


def canvas_font_source_get(node):
    legacy_font = bool(node.asset_name or resolve_asset_type(node.asset_path) == 'FONT')
    return node.get('font_source', int(legacy_font))


def canvas_font_source_set(node, value):
    node['font_source'] = value
    mark_tree_dirty(node, None)


def get_blf_font_id(node):
    if node is None:
        return 0
    if node.font_source == 'CUSTOM':
        for font in canvas_custom_font_faces(node):
            if font is not None:
                font_id = canvas_blf_load_datablock(font)
                if font_id is not None:
                    return font_id
        font = bpy.data.fonts.get(node.asset_name) if node.asset_name else None
        if font is None and node.asset_name:
            font = next((item for item in bpy.data.fonts
                         if os.path.basename(bpy.path.abspath(item.filepath)) == node.asset_name), None)
        if font is not None:
            font_id = canvas_blf_load_datablock(font)
            if font_id is not None:
                return font_id
        if resolve_asset_type(node.asset_path) == 'FONT':
            directory = os.path.dirname(node.id_data.export_filepath or '')
            path = node.asset_path if node.asset_path.startswith('//') else os.path.join(directory, node.asset_path)
            font_id = canvas_blf_load_path(path)
            if font_id is not None:
                return font_id
    for font in canvas_theme_font_faces(node):
        if font is not None:
            font_id = canvas_blf_load_datablock(font)
            if font_id is not None:
                return font_id
    return canvas_blf_load_path(canvas_current_theme(node.id_data).get('FONT_PATH')) or 0


_PACKED_BLF_FONTS = {}
_PACKED_FONT_DIRECTORY = None


def canvas_blf_load_datablock(font):
    global _PACKED_FONT_DIRECTORY
    if font.filepath == '<builtin>':
        return 0
    packed = font.packed_file
    if packed:
        key = (font.as_pointer(), font.filepath, packed.as_pointer(), packed.size)
        if key not in _PACKED_BLF_FONTS:
            import tempfile
            try:
                if _PACKED_FONT_DIRECTORY is None:
                    _PACKED_FONT_DIRECTORY = tempfile.TemporaryDirectory(prefix='armory-fonts-', ignore_cleanup_errors=True)
                suffix = os.path.splitext(font.filepath)[1] or '.ttf'
                with tempfile.NamedTemporaryFile(dir=_PACKED_FONT_DIRECTORY.name, suffix=suffix, delete=False) as stream:
                    stream.write(packed.data)
                # BLF can keep the font file open until the font is unloaded.
                _PACKED_BLF_FONTS[key] = canvas_blf_load_path(stream.name)
            except (OSError, RuntimeError):
                pass
        font_id = _PACKED_BLF_FONTS.get(key)
        if font_id is not None:
            return font_id
    return canvas_blf_load_path(bpy.path.abspath(font.filepath, library=font.library))


def canvas_blf_load_path(path):
    if not isinstance(path, str) or not path.strip():
        return None
    abs_fp = os.path.abspath(bpy.path.abspath(path))
    if not os.path.isfile(abs_fp):
        return None
    cached_id = _BLF_FONT_CACHE.get(abs_fp)
    if cached_id is not None and cached_id >= 0:
        return cached_id
    try:
        fid = blf.load(abs_fp)
        if fid >= 0:
            _BLF_FONT_CACHE[abs_fp] = fid
            return fid
    except Exception:
        pass
    return None

def get_canvas_image(node):
    if node.asset_type != 'IMAGE':
        return None
    if node.asset_image is not None:
        return node.asset_image

    # Existing .blend files may lack an image pointer. Match the path first
    # so identically named files in different directories remain distinct.
    if node.asset_path:
        path = os.path.normcase(os.path.normpath(bpy.path.abspath(node.asset_path)))
        for image in bpy.data.images:
            if image.filepath and os.path.normcase(os.path.normpath(
                    bpy.path.abspath(image.filepath, library=image.library))) == path:
                return image
        return None
    return bpy.data.images.get(node.asset_name)


def update_button_image(node, context):
    node.button_image = None
    if resolve_asset_type(node.button_image_path) == 'IMAGE':
        try:
            node.button_image = bpy.data.images.load(bpy.path.abspath(node.button_image_path), check_existing=True)
        except (OSError, RuntimeError):
            pass
    mark_tree_dirty(node, context)


def apply_image_aspect_ratio(node):
    if not node or node.asset_type != 'IMAGE' or node.slice_enabled:
        return
    img = get_canvas_image(node)
    if img and len(img.size) >= 2:
        img_w, img_h = img.size[0], img.size[1]
        if img_w > 0 and img_h > 0:
            aspect = img_w / float(img_h)
            tree = node.id_data
            manual = active_layout_parent(node) is None
            center = canvas_element_pose(node, tree)[0] if manual else None
            node.height = max(1, int(round(node.width / aspect)))
            if center is not None:
                invalidate_canvas_geometry(tree)
                canvas_reposition_visual_center(tree, node, center, preserve_lock=False)

def canvas_set_image_size(node, axis, size):
    image = get_canvas_image(node)
    if image is None or not all(image.size):
        setattr(node, axis, size)
        return
    tree = node.id_data
    center = canvas_element_pose(node, tree)[0] if active_layout_parent(node) is None else None
    image_width, image_height = image.size
    aspect = image_width / image_height
    width = size if axis == 'width' else max(1, round(size * aspect))
    height = size if axis == 'height' else max(1, round(size / aspect))
    node.width, node.height = width, height
    if center is not None:
        invalidate_canvas_geometry(tree)
        canvas_reposition_visual_center(tree, node, center)


def on_keep_aspect_update(self, context):
    if self.keep_aspect_ratio and self.asset_type == 'IMAGE':
        apply_image_aspect_ratio(self)
    mark_tree_dirty(self, context)

def on_asset_path_update(self, context):
    for key in ('_armory_imported_asset_name', '_armory_imported_display_name',
                '_armory_imported_asset_path'):
        if key in self:
            del self[key]
    self.asset_image = None
    detected = resolve_asset_type(self.asset_path)
    self.asset_type = detected
    if self.asset_path:
        self.asset_name = os.path.basename(self.asset_path.replace('\\', '/'))
    else:
        self.asset_name = ""
    if detected == 'FONT':
        try:
            bpy.data.fonts.load(bpy.path.abspath(self.asset_path), check_existing=True)
        except Exception:
            pass
    elif detected == 'IMAGE':
        try:
            self.asset_image = bpy.data.images.load(bpy.path.abspath(self.asset_path), check_existing=True)
            if self.keep_aspect_ratio:
                apply_image_aspect_ratio(self)
        except (OSError, RuntimeError) as exc:
            print(f'Armory Canvas: unable to load image {self.asset_path}: {exc}')
    mark_tree_dirty(self, context)

def reset_step_preview(self, context):
    self.pop('_preview_step_value', None)
    mark_tree_dirty(self, context)


def reset_switch_preview(self, context):
    self.pop('_preview_switch_value', None)
    mark_tree_dirty(self, context)


def on_progress_value_update(self, context):
    # Zui progress range: minimum 0, maximum defined by Total Progress.
    maximum = max(1, int(self.progress_total))
    if self.progress_at > maximum:
        self.progress_at = maximum
    mark_tree_dirty(self, context)

def on_preview_combo_index_update(self, context):
    options = simulation_options(self)
    if self.preview_combo_index >= len(options):
        self.preview_combo_index = max(0, len(options) - 1)
    if context and context.area:
        context.area.tag_redraw()

def on_preview_combo_items_update(self, context):
    on_preview_combo_index_update(self, context)

def on_progress_total_update(self, context):
    if self.progress_at > self.progress_total:
        self.progress_at = self.progress_total
    mark_tree_dirty(self, context)

CANVAS_ANCHOR_ITEMS = [
    ('0', "Top Left", ""), ('1', "Top Center", ""), ('2', "Top Right", ""),
    ('3', "Middle Left", ""), ('4', "Center", ""), ('5', "Middle Right", ""),
    ('6', "Bottom Left", ""), ('7', "Bottom Center", ""), ('8', "Bottom Right", ""),
]


STRETCH_ITEMS = (
    ('NONE', "None", "Keep the element size fixed", 0),
    ('WIDTH', "Width", "Follow the width of the parent or canvas", 1),
    ('HEIGHT', "Height", "Follow the height of the parent or canvas", 2),
    ('BOTH', "Both", "Follow the width and height of the parent or canvas", 3),
)
STRETCH_VALUES = {item[0]: item[3] for item in STRETCH_ITEMS}


_RESPONSIVE_FIELDS = {
    'width': (0, 150), 'height': (0, 48), 'anchor': ('INHERIT', '0'),
    'stretch': ('INHERIT', 'NONE'), 'spacing': (-1, 0),
    'direction': ('INHERIT', 'NONE'),
    'position': (False, None), 'stretch_offsets': (False, None), 'margin': (False, None),
}
_RESPONSIVE_VECTORS = {'position': 2, 'stretch_offsets': 2, 'margin': 4}


def canvas_responsive_orientation(tree):
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == tree and 'orientation' in cache:
        return cache['orientation']
    width, height = canvas_preview_resolution(tree)
    ratio = width / height
    orientation = None
    if width < height and ratio <= tree.responsive_portrait_max + 1e-7:
        orientation = 'portrait'
    elif width > height and ratio >= tree.responsive_landscape_min - 1e-7:
        orientation = 'landscape'
    if cache is not None and cache['tree'] == tree:
        cache['orientation'] = orientation
    return orientation


def canvas_responsive_value(node, field, default, *, preview=True):
    if not preview:
        return default
    vector = field in _RESPONSIVE_VECTORS
    suffix = field + '_enabled' if vector else field
    if f'responsive_portrait_{suffix}' not in node and f'responsive_landscape_{suffix}' not in node:
        return default
    tree = node.id_data
    if tree.as_pointer() in _canvas_exports or canvas_entire_layout_layer(node) is not None:
        return default
    orientation = canvas_responsive_orientation(tree)
    if orientation is None or not getattr(node, f'responsive_{orientation}_enabled'):
        return default
    prop = f'responsive_{orientation}_{field}'
    if vector:
        return getattr(node, prop) if node.get(prop + '_enabled', False) else default
    value = getattr(node, prop)
    return default if value == _RESPONSIVE_FIELDS[field][0] else value


def canvas_layout_direction(node, *, preview=True):
    return canvas_responsive_value(node, 'direction', node.radio_layout_mode, preview=preview)


def canvas_layout_spacing(node, *, preview=True):
    return canvas_layer_pixels(node, canvas_responsive_value(
        node, 'spacing', node.radio_spacing, preview=preview), preview=preview)


def canvas_layout_position(node, *, preview=True):
    values = canvas_responsive_value(node, 'position', (canvas_transform_value(node, 'pos_x', 40, preview=preview),
         canvas_transform_value(node, 'pos_y', 40, preview=preview)), preview=preview)
    return tuple(canvas_layer_pixels(node, value, preview=preview) for value in values)


def canvas_layout_anchor(node, *, preview=True):
    return int(canvas_responsive_value(node, 'anchor', node.anchor, preview=preview))


def canvas_layout_stretch(node, *, preview=True):
    mode = canvas_responsive_value(node, 'stretch', 'INHERIT', preview=preview)
    return STRETCH_VALUES[mode] if mode != 'INHERIT' else node.get('_stretch_mode', 0)


def canvas_layout_preferred(node, axis, *, preview=True):
    return canvas_responsive_value(node, axis, canvas_transform_value(node, axis, _RESPONSIVE_FIELDS[axis][1], preview=preview), preview=preview)


def canvas_responsive_document(node):
    data = {}
    for orientation in ('portrait', 'landscape'):
        prefix = f'responsive_{orientation}_'
        values = {}
        for field in _RESPONSIVE_FIELDS:
            key = prefix + field
            if field in _RESPONSIVE_VECTORS:
                if node.get(key + '_enabled', False):
                    values[field] = list(getattr(node, key))
            elif key in node:
                value = getattr(node, key)
                if value != _RESPONSIVE_FIELDS[field][0]:
                    values[field] = value
        if not getattr(node, prefix + 'enabled'):
            values['enabled'] = False
        if values:
            data[orientation] = values
    return data


def restore_canvas_responsive(node, data):
    if not isinstance(data, dict):
        return
    for orientation in ('portrait', 'landscape'):
        fields = data.get(orientation)
        if not isinstance(fields, dict):
            continue
        setattr(node, f'responsive_{orientation}_enabled', fields.get('enabled') is not False)
        for field, value in fields.items():
            if field not in _RESPONSIVE_FIELDS:
                continue
            key = f'responsive_{orientation}_{field}'
            if field in _RESPONSIVE_VECTORS:
                if not (isinstance(value, list) and len(value) == _RESPONSIVE_VECTORS[field]
                        and all(type(number) is int for number in value)):
                    continue
            elif type(value) is not type(_RESPONSIVE_FIELDS[field][0]):
                continue
            try:
                setattr(node, key, value)
                if field in _RESPONSIVE_VECTORS:
                    setattr(node, key + '_enabled', True)
            except (TypeError, ValueError, OverflowError):
                continue


def draw_canvas_responsive_layout(layout, node, is_container):
    box = layout.box()
    box.prop(node, 'responsive_edit_layout', expand=True)
    orientation = node.responsive_edit_layout
    if orientation == 'BASE':
        box.label(text="Base uses the regular Transform and Layout settings")
        return
    prefix = f'responsive_{orientation.lower()}_'
    controls = box.row(align=True)
    controls.context_pointer_set("canvas_element", node)
    controls.prop(node, prefix + 'enabled', text="Enable Overrides", toggle=True)
    controls.operator("node.armory_canvas_reset_overrides", text="Reset").orientation = orientation
    enabled = getattr(node, prefix + 'enabled')
    if not enabled:
        box.label(text="Base layout is active")
    box = box.column()
    box.enabled = enabled
    row = box.row(align=True)
    row.prop(node, prefix + 'width')
    row.prop(node, prefix + 'height')
    box.label(text="Zero width or height inherits Base")
    box.prop(node, prefix + 'anchor')
    box.prop(node, prefix + 'stretch')
    for field, label in (('position', 'Position'), ('stretch_offsets', 'Stretch Size Offset'),
                         ('margin', 'Margin in Parent Layout')):
        key = prefix + field
        box.prop(node, key + '_enabled', text=label)
        if getattr(node, key + '_enabled'):
            axes = ('Left', 'Right', 'Top', 'Bottom') if field == 'margin' else ('X', 'Y')
            if field == 'margin':
                draw_canvas_pair(box, node, key, None, axes[:2])
                draw_canvas_pair(box, node, key, None, axes[2:], first_index=2)
            else:
                draw_canvas_pair(box, node, key, None, axes)
    if is_container:
        box.prop(node, prefix + 'direction')
        box.prop(node, prefix + 'spacing')


def canvas_container_size(node, axis, visited, *, preview=True):
    parent = get_parent_node(node)
    if parent is not None and parent not in visited:
        return canvas_element_size(parent, axis, visited, preview=preview)
    tree = node.id_data
    if preview:
        return canvas_preview_size(tree)[0 if axis == 'width' else 1]
    return canvas_oriented_size(tree)[axis == 'height']


def canvas_element_size(node, axis, visited=None, *, preview=True):
    cache = _canvas_draw_cache
    if cache is None or cache['tree'] != node.id_data or not preview or visited is not None:
        return calculate_canvas_element_size(node, axis, visited, preview=preview)
    sizes = cache.setdefault('sizes', {})
    key = (node, axis)
    if key not in sizes:
        sizes[key] = calculate_canvas_element_size(node, axis, None, preview=True)
    return sizes[key]


def calculate_canvas_element_size(node, axis, visited, *, preview):
    if canvas_is_layer(node):
        return canvas_layer_frame(node, preview=preview)[2 + (axis == 'height')]
    if preview and node.armory_type == '3' and node.container_ui == 'WINDOW' and simulation_value(node, 'maximized', False):
        layer = canvas_entire_layout_layer(node)
        size = canvas_layer_frame(layer)[2:] if layer is not None else canvas_preview_size(node.id_data)
        return size[axis == 'height']
    index = int(axis == 'height')
    box = layout_child_box(node.id_data, node, preview=preview, visited=visited)
    if box is not None:
        size = box[2 + index]
    elif canvas_layout_stretch(node, preview=preview) & (1 << index):
        ancestors = {node} if visited is None else visited | {node}
        container = canvas_container_size(node, axis, ancestors, preview=preview)
        offsets = canvas_responsive_value(node, 'stretch_offsets',
            (canvas_transform_value(node, '_stretch_width', 0, preview=preview),
             canvas_transform_value(node, '_stretch_height', 0, preview=preview)), preview=preview)
        size = clamp_canvas_size(node, index, container + canvas_layer_pixels(node, offsets[index], preview=preview))
    else:
        size = clamp_canvas_size(node, index, canvas_layer_pixels(node, canvas_layout_preferred(node, axis, preview=preview), preview=preview))
    bounds = canvas_child_margin_bounds(node, index, visited, preview=preview)
    return min(size, bounds[1] - bounds[0]) if bounds is not None else size


def set_canvas_element_size(node, axis, size):
    scale = canvas_layer_scale(node)
    node[axis] = size if scale == 1 else size / scale
    bit = 1 if axis == 'width' else 2
    if node.get('_stretch_mode', 0) & bit and active_layout_parent(node) is None:
        node['_stretch_' + axis] = (size - canvas_container_size(node, axis, {node})) / scale


def set_canvas_axis_fill(node, axis, fill):
    bit = 1 << axis
    mode = node.get('_stretch_mode', 0)
    set_canvas_stretch_mode(node, (mode | bit) if fill else (mode & ~bit))
    if fill and active_layout_parent(node) is None:
        node['_stretch_' + ('width' if axis == 0 else 'height')] = 0
        node['pos_x' if axis == 0 else 'pos_y'] = 0
    mark_tree_dirty(node, None)


def set_canvas_stretch_mode(node, mode):
    if active_layout_parent(node) is not None:
        node['_stretch_mode'] = mode
        return
    width, height = node.width, node.height
    node['_stretch_mode'] = mode
    node.width, node.height = width, height


_canvas_hierarchy_rename = {}
_canvas_hierarchy_rename_focus = set()


def set_canvas_hierarchy_name(node, value):
    node.element_name = value
    key = node.id_data.session_uid
    _canvas_hierarchy_rename.pop(key, None)
    _canvas_hierarchy_rename_focus.discard(key)


def set_canvas_hierarchy_selected(node, selected):
    if element_selection_locked(node):
        return
    tree = node.id_data
    if selected:
        activate_canvas_node(tree, node, exclusive=False)
    else:
        node.select = False
        if tree.nodes.active == node:
            remaining = canvas_selected_nodes(tree)
            activate_canvas_node(tree, remaining[-1] if remaining else None, exclusive=False)
    if tree.nodes.active is None:
        tree.active_element_index = -1


def set_canvas_hierarchy_locked(node, locked):
    if locked_group_for(node) is not None:
        return
    if canvas_is_layer(node) or node.children_locked:
        set_canvas_group_locked(node, locked, include_parent=True)
    else:
        node.group_locked = locked


CANVAS_CLICK_ACTIONS = [
        ('NONE', "None", ""), ('SHOW', "Show", ""), ('HIDE', "Hide", ""),
        ('TOGGLE', "Toggle Visibility", ""), ('OPEN_DIALOG', "Open Dialog", ""),
        ('CONFIRM', "Confirm Dialog", ""),
    ]


class ArmoryCanvasClickTarget(PropertyGroup):
    target: StringProperty(update=mark_tree_dirty)


class ArmoryCanvasClickBehavior(PropertyGroup):
    action: EnumProperty(name="Action", items=CANVAS_CLICK_ACTIONS, update=mark_tree_dirty)
    target: StringProperty(name="Target", update=mark_tree_dirty)
    additional_targets: CollectionProperty(type=ArmoryCanvasClickTarget)
    title: StringProperty(name="Title", update=mark_tree_dirty)
    message: StringProperty(name="Message", update=mark_tree_dirty)
    event: StringProperty(name="Confirm Event", update=mark_tree_dirty)


def migrate_canvas_click_behaviors(node):
    old_action = node.click_action
    names = (node.click_target, *(entry.target for entry in node.click_additional_targets))
    if old_action != 'NONE':
        behavior = node.click_behaviors.add()
        behavior.action, behavior.target = old_action, node.click_target
        for entry in node.click_additional_targets:
            behavior.additional_targets.add().target = entry.target
        behavior.title, behavior.message, behavior.event = node.dialog_title, node.dialog_message, node.dialog_event
        node.click_behaviors.move(len(node.click_behaviors) - 1, 0)
    if old_action == 'HIDE' and node.click_show_target and node.click_show_target not in names:
        behavior = node.click_behaviors.add()
        behavior.action, behavior.target = 'SHOW', node.click_show_target
        node.click_behaviors.move(len(node.click_behaviors) - 1, 1)
    node.click_action = 'NONE'
    node.click_target = ""
    node.click_additional_targets.clear()
    node.click_show_target = ""


class ArmoryCanvasNodeBase(Node):
    @classmethod
    def poll(cls, ntree):
        return ntree.bl_idname == 'ArmoryCanvasTreeType'

    default_armory_type = '12'
    node_group_category = 'SHAPES'

    z_order: IntProperty(name="Outliner Order", default=0, update=mark_canvas_order_dirty)
    children_locked: BoolProperty(name="Lock Descendants",
                                  get=lambda n: bool(n.get('_children_locked', False)),
                                  set=lambda n,v: n.__setitem__('_children_locked', bool(v)))
    selectable: BoolProperty(name="Select", description="Allow this element to be selected",
                             default=True, update=update_canvas_selectable)
    group_locked: BoolProperty(
        name="Lock Position", description="Lock this element’s X and Y position",
        default=False, update=mark_tree_dirty,
    )
    outliner_expanded: BoolProperty(
        name="Expand Children",
        description="Expand or collapse child elements in the Outliner Hierarchy",
        default=True
    )
    armory_type: EnumProperty(name="Type", items=ELEMENT_TYPE_ITEMS, default='12', update=mark_tree_dirty)
    element_name: StringProperty(name="Name", default="Element", update=mark_tree_dirty)
    hierarchy_name: StringProperty(name="Name", options={'SKIP_SAVE'},
                                   get=lambda node: node.element_name, set=set_canvas_hierarchy_name)
    hierarchy_selected: BoolProperty(name="Select", description="Click or drag to select or deselect rows",
                                      options={'SKIP_SAVE'}, get=lambda node: node.select,
                                      set=set_canvas_hierarchy_selected)
    hierarchy_locked: BoolProperty(name="Lock", description="Click or drag to lock or unlock positions",
                                   options={'SKIP_SAVE'},
                                   get=lambda node: node.group_locked or node.children_locked or locked_group_for(node) is not None,
                                   set=set_canvas_hierarchy_locked)
    event_name: StringProperty(name="Event", default="", update=mark_tree_dirty)
    pos_x: IntProperty(name="X", default=40, update=mark_tree_dirty,
        get=lambda node: canvas_layer_pixels(node, canvas_transform_value(node, 'pos_x', 40)),
        set=lambda node, value: canvas_set_scaled_position(node, 'pos_x', value))
    pos_y: IntProperty(name="Y", default=40, update=mark_tree_dirty,
        get=lambda node: canvas_layer_pixels(node, canvas_transform_value(node, 'pos_y', 40)),
        set=lambda node, value: canvas_set_scaled_position(node, 'pos_y', value))
    width: IntProperty(
        name="Width", default=150, min=1, update=mark_tree_dirty,
        get=lambda node: canvas_element_size(node, 'width'),
        set=lambda node, size: set_canvas_element_size(node, 'width', size),
    )
    height: IntProperty(
        name="Height", default=48, min=1, update=mark_tree_dirty,
        get=lambda node: canvas_element_size(node, 'height'),
        set=lambda node, size: set_canvas_element_size(node, 'height', size),
    )
    responsive_base_width: IntProperty(name="Base Width", min=1, update=mark_tree_dirty,
        get=lambda node: max(1, round(node.get('width', 150))),
        set=lambda node, value: node.__setitem__('width', value))
    responsive_base_height: IntProperty(name="Base Height", min=1, update=mark_tree_dirty,
        get=lambda node: max(1, round(node.get('height', 48))),
        set=lambda node, value: node.__setitem__('height', value))
    locked_image_width: IntProperty(name="Width", min=1, options={'SKIP_SAVE'},
        get=lambda node: node.width, set=lambda node, value: canvas_set_image_size(node, 'width', value))
    locked_image_height: IntProperty(name="Height", min=1, options={'SKIP_SAVE'},
        get=lambda node: node.height, set=lambda node, value: canvas_set_image_size(node, 'height', value))
    stretch_mode: EnumProperty(
        name="Stretch", items=STRETCH_ITEMS,
        get=lambda node: node.get('_stretch_mode', 0), set=set_canvas_stretch_mode,
        update=mark_tree_dirty,
    )
    responsive_edit_layout: EnumProperty(name="Responsive Layout", items=[
        ('BASE', "Base", ""), ('PORTRAIT', "Portrait", ""), ('LANDSCAPE', "Landscape", ""),
    ], default='BASE', options={'SKIP_SAVE'})
    rotation: FloatProperty(name="Rotation", default=0.0, subtype='ANGLE', update=mark_tree_dirty)
    visible: BoolProperty(name="Visible", default=True, update=mark_tree_dirty)

    # Keep the old RNA identifiers so existing Blender files keep their layout settings.
    radio_layout_mode: EnumProperty(
        name="Layout Group",
        description="Arrange direct children vertically or horizontally in Outliner order",
        items=[
            ('NONE', "Manual", "Keep manual X/Y positions"),
            ('VERTICAL', "Vertical", "Stack children top-to-bottom"),
            ('HORIZONTAL', "Horizontal", "Line up children left-to-right"),
            ('GRID', "Grid", "Arrange children in cells, row by row"),
        ],
        default='NONE',
        update=mark_tree_dirty,
    )
    grid_rows: IntProperty(name="Rows", description="Minimum row count; overflow creates extra rows", min=1, max=256, default=2, update=mark_tree_dirty)
    grid_columns: IntProperty(name="Columns", min=1, max=256, default=2, update=mark_tree_dirty)
    min_size: IntVectorProperty(name="Minimum Size", size=2, min=0, default=(0, 0), update=mark_tree_dirty)
    max_size: IntVectorProperty(name="Maximum Size", description="Zero means no maximum; a minimum takes precedence", size=2, min=0, default=(0, 0), update=mark_tree_dirty)
    wrap_text: BoolProperty(name="Word Wrap", default=False, update=mark_tree_dirty)
    wrap_width: IntProperty(name="Max Line Width", description="Pixels; zero uses the element width", min=0, default=0, update=mark_tree_dirty)
    disabled: BoolProperty(name="Disabled", description="Draw the control in grey and prevent interaction", default=False, update=mark_tree_dirty)
    slice_enabled: BoolProperty(name="9-Slice", get=lambda n: n.get('_slice_enabled', any(n.slice_borders)),
                                set=lambda n,v: n.__setitem__('_slice_enabled', bool(v)), update=mark_tree_dirty)
    slice_borders: IntVectorProperty(name="9-Slice Borders", description="Source texture pixels, left/right/top/bottom; all zero disables slicing", size=4, min=0, default=(0, 0, 0, 0), update=mark_tree_dirty)
    use_corner_radii: BoolProperty(name="Individual Corners", default=False, update=mark_tree_dirty)
    corner_radii: IntVectorProperty(name="Corner Radii", size=4, min=0, default=(0, 0, 0, 0),
        description="Top left, top right, bottom left, bottom right in canvas pixels", update=mark_tree_dirty)
    corner_radius: IntProperty(name="Corner Radius", min=0, default=0, update=mark_tree_dirty)
    outside_text_shadow: BoolProperty(name="Outside Text Shadow", default=False, update=mark_tree_dirty)
    shadow_enabled: BoolProperty(name="Drop Shadow", default=False, update=mark_tree_dirty)
    shadow_offset: IntVectorProperty(name="Shadow Offset", description="X right, Y down", size=2, default=(4, 4), update=mark_tree_dirty)
    shadow_color: FloatVectorProperty(name="Shadow Color", size=4, subtype='COLOR', min=0, max=1, default=(0, 0, 0, 0.35), update=mark_tree_dirty)
    mask_children: BoolProperty(name="Mask", description="Clip descendants to this element's rectangular bounds", update=mark_tree_dirty)
    scroll_content: IntVectorProperty(name="Content Size", size=2, min=0, default=(0, 0), description="Minimum scrollable width and height in canvas pixels", update=mark_tree_dirty)
    scroll_bar_size: IntVectorProperty(name="Scrollbar Size", size=2, default=(8, 8), min=1, max=1024, update=mark_tree_dirty)
    scroll_bar_color: FloatVectorProperty(name="Thumb Color", subtype='COLOR', size=4, min=0, max=1,
                                         default=(0.50, 0.61, 0.67, 0.98), update=mark_tree_dirty)
    scroll_track_color: FloatVectorProperty(name="Track Color", subtype='COLOR', size=4, min=0, max=1,
                                           default=(0.04, 0.06, 0.08, 0.7), update=mark_tree_dirty)
    limit_child_margin: BoolProperty(
        name="Limit Children to Margin", description="Keep direct children inside these insets, including manually positioned children",
        update=mark_tree_dirty)
    child_margin: IntVectorProperty(
        name="Child Margin", description="Left, right, top and bottom inset from this parent's edges",
        size=4, min=0, max=32767, default=(0, 0, 0, 0), update=mark_tree_dirty)
    layout_margin: IntVectorProperty(
        name="Margin", description="Space outside this element in a parent layout group, in canvas pixels",
        size=4, min=0, max=32767, default=(0, 0, 0, 0), update=mark_tree_dirty)
    character_spacing: IntProperty(name="Character Spacing", description="Extra pixels between characters",
                                   min=-128, max=512, default=0, update=mark_tree_dirty)
    line_spacing: IntProperty(name="Line Spacing", description="Extra pixels between text baselines",
                              min=-128, max=512, default=0, update=mark_tree_dirty)
    paragraph_spacing: IntProperty(name="Paragraph Spacing", description="Extra pixels after an explicit line break",
                                   min=0, max=512, default=0, update=mark_tree_dirty)
    text_padding_vertical: IntVectorProperty(name="Vertical Padding", size=2, default=(0, 0),
                                              min=0, update=mark_tree_dirty)
    visible_element_type: EnumProperty(
        name="Type", items=canvas_visible_element_types,
        get=lambda node: canvas_shape_type(int(node.armory_type)), set=canvas_set_visible_type,
    )
    shape_fill: BoolProperty(
        name="Fill", get=lambda node: bool(node.get('shape_fill',
            int(node.armory_type) in CANVAS_OUTLINE_SHAPES or canvas_scroll_enabled(node))),
        set=lambda node, value: node.__setitem__('shape_fill', bool(value)), update=mark_tree_dirty,
    )
    line_enabled: BoolProperty(name="Line", default=False, update=mark_tree_dirty)
    line_color: FloatVectorProperty(
        name="Color", subtype='COLOR', size=4, min=0, max=1,
        get=lambda node: tuple(node.get('line_color', canvas_element_color(node, int(node.armory_type))
                   if int(node.armory_type) in CANVAS_SHAPE_TYPES and not node.shape_fill
                   and not node.line_enabled else (0, 0, 0, 1))),
        set=lambda node, value: node.__setitem__('line_color', list(value)), update=mark_tree_dirty,
    )
    line_thickness: FloatProperty(
        name="Thickness", min=0.1, max=256,
        get=lambda node: float(node.get('line_thickness', node.strength
                   if int(node.armory_type) in CANVAS_FILLED_SHAPES and not node.line_enabled else 1)),
        set=lambda node, value: node.__setitem__('line_thickness', value), update=mark_tree_dirty,
    )
    line_position: EnumProperty(name="Position", items=[
        ('OUTSIDE', "Outside", ""), ('INSIDE', "Inside", ""), ('CENTER', "Center", ""),
    ], default='CENTER', update=mark_tree_dirty)
    scroll_axes: BoolVectorProperty(name="Scroll Axes", description="Enable clipping and scrolling along either axis", size=2, default=(False, False), update=mark_tree_dirty)
    preview_scroll: FloatVectorProperty(name="Preview Scroll", description="Current preview offset in canvas pixels", size=2, min=0, default=(0, 0), update=update_preview_scroll)
    button_variant: EnumProperty(name="Type", items=[('DEFAULT', "Default", "", 0), ('STEPPER', "Numeric Stepper", "", 1)],
        get=lambda node: int(node.control_variant == 'STEPPER'),
        set=lambda node, value: setattr(node, 'control_variant', 'STEPPER' if value else 'DEFAULT'))
    check_variant: EnumProperty(name="Type", items=[('DEFAULT', "Default", "", 0), ('SWITCH', "Toggle Switch", "", 1)],
        get=lambda node: int(node.control_variant == 'SWITCH'),
        set=lambda node, value: setattr(node, 'control_variant', 'SWITCH' if value else 'DEFAULT'))
    control_variant: EnumProperty(name="Control", items=[('DEFAULT', "Default", ""), ('STEPPER', "Numeric Stepper", ""), ('SWITCH', "Toggle Switch", "")], default='DEFAULT', update=mark_tree_dirty)
    step_min: FloatProperty(name="Minimum", default=0, update=mark_tree_dirty)
    step_max: FloatProperty(name="Maximum", default=100, update=mark_tree_dirty)
    step_amount: FloatProperty(name="Step", min=0.000001, default=1, update=mark_tree_dirty)
    step_initial: FloatProperty(name="Initial Value", default=0, update=reset_step_preview)
    switch_initial: BoolProperty(name="Initially On", default=False, update=reset_switch_preview)

    radio_spacing: IntProperty(
        name="Spacing",
        description="Gap in pixels between layout children",
        default=8, min=0, max=512,
        update=mark_tree_dirty,
    )
    layout_padding: IntVectorProperty(
        name="Padding", description="Left, right, top and bottom padding in pixels",
        size=4, default=(0, 0, 0, 0), min=0, update=mark_tree_dirty,
    )
    layout_child_alignment: EnumProperty(
        name="Child Alignment", items=CANVAS_ANCHOR_ITEMS, default='0', update=mark_tree_dirty,
    )
    layout_use_child_scale: BoolProperty(name="Use Child Scale",
        description="Keep each child's authored size and reserve space for its non-visual-only offset scale",
        default=False, update=mark_tree_dirty)
    offset_position: FloatVectorProperty(name="Position Offset", size=2, default=(0, 0), update=mark_tree_dirty)
    offset_rotation: FloatProperty(name="Rotation Offset", subtype='ANGLE', default=0, update=mark_tree_dirty)
    offset_scale: FloatProperty(name="Legacy Scale Offset", default=1, min=0.01, max=100,
                                options={'HIDDEN', 'ANIMATABLE'}, update=mark_tree_dirty)
    offset_scale_xy: FloatVectorProperty(name="Scale", size=2, default=(1, 1), min=0.01, max=100,
        get=lambda node: node.get("offset_scale_xy", (node.offset_scale, node.offset_scale)),
        set=lambda node, value: node.__setitem__("offset_scale_xy", list(value)), update=mark_tree_dirty)
    offset_transform_expanded: BoolProperty(name="Transform Offset", default=False, options=set())
    offset_visual_only: BoolProperty(name="Visual Only", default=True,
        description="Keep the original interaction bounds and layout footprint", update=mark_tree_dirty)
    layout_control_size: BoolVectorProperty(
        name="Control Child Size", size=2, default=(False, False), update=mark_tree_dirty,
        description="Let the group resize children on this axis. Disable to keep each child's authored size",
    )
    layout_force_expand: BoolVectorProperty(
        name="Child Force Expand", size=2, default=(False, False), update=mark_tree_dirty,
    )
    layout_weighted: BoolProperty(name="Weighted Layout", default=False, update=mark_tree_dirty)
    layout_weight: FloatProperty(name="Layout Weight", default=1, min=.001, update=mark_tree_dirty)
    content_tab_group_name: StringProperty(options={'HIDDEN'})
    tab_group_selector: EnumProperty(
        name="Tab Group",
        items=lambda node, context: canvas_tab_group_selector_items(node, context),
        get=lambda node: canvas_tab_group_selector_get(node),
        set=lambda node, value: canvas_tab_group_selector_set(node, value),
    )
    tab_visibility_selector: EnumProperty(name="Visible With Tab",
        items=lambda node, context: canvas_tab_selector_items(node, context),
        get=lambda node: canvas_tab_selector_get(node),
        set=lambda node, value: canvas_tab_selector_set(node, value))
    visible_with_tab: StringProperty(name="Visible With Tab",
        description="Show this element and its children when this tab is selected in Preview. Keep their normal Parent for positioning",
        update=mark_tree_dirty)
    tab_group: BoolProperty(name="Tab Group", default=False, update=mark_tree_dirty)
    header_behavior: EnumProperty(name="Behavior", items=[
        ('BUTTON', "Button", ""), ('TAB', "Tab", "Selects this header and shows elements assigned with Visible With Tab"),
        ('PANEL', "Collapsible Panel", "Shows or hides its children"),
    ], default='BUTTON', update=mark_tree_dirty)
    panel_open: BoolProperty(name="Initially Expanded", default=True, update=mark_tree_dirty)
    tab_initial_index: IntProperty(name="Initial Tab", default=0, min=0, update=mark_tree_dirty)
    text_background: BoolProperty(name="Text Background", default=False, update=mark_tree_dirty)
    text_background_color: FloatVectorProperty(name="Background", subtype='COLOR', size=4,
        min=0, max=1, default=(.05, .05, .05, 1), update=mark_tree_dirty)
    tooltip_text: StringProperty(name="Tooltip Text", update=mark_tree_dirty)
    tooltip_image: PointerProperty(name="Tooltip Image", type=bpy.types.Image, update=mark_tree_dirty)
    layout_proportional: BoolProperty(
        name="Equal Distribution",
        description="Give children equal slots. Control Child Size determines which axes fill the slot",
        default=False, update=mark_tree_dirty,
    )
    layout_reverse: BoolProperty(name="Reverse Order", default=False, update=mark_tree_dirty)
    size_mode_x: EnumProperty(
        items=(('FIXED', "Fixed", "", 0), ('FILL', "Fill", "", 1)),
        get=lambda node: int(bool(node.get('_stretch_mode', 0) & 1)),
        set=lambda node, value: set_canvas_axis_fill(node, 0, value))
    size_mode_y: EnumProperty(
        items=(('FIXED', "Fixed", "", 0), ('FILL', "Fill", "", 1)),
        get=lambda node: int(bool(node.get('_stretch_mode', 0) & 2)),
        set=lambda node, value: set_canvas_axis_fill(node, 1, value))
    layout_mode: EnumProperty(
        name="Layout Mode",
        items=(('MANAGED', "Managed by Parent", "Follow the parent container layout", 0),
               ('ANCHORED', "Anchored", "Position with anchors independently of the container", 1)),
        get=lambda node: int(node.ignore_parent_layout),
        set=lambda node, value: setattr(node, "ignore_parent_layout", bool(value)))
    ignore_parent_layout: BoolProperty(name="Ignore Parent Layout", default=False, update=mark_tree_dirty)
    radio_simulate: BoolProperty(
        name="Simulate Radio Group",
        description="Click child Radio elements on the canvas to preview exclusive selection (preview only)",
        default=False,
    )

    text_content: StringProperty(name="Text", default="", update=mark_tree_dirty)
    font_size: IntProperty(
        name="Font Size",
        description="Fixed font size in pixels in the Blender preview",
        default=24, min=4, max=256,
        update=mark_tree_dirty
    )
    font_mode: EnumProperty(
        name="Font Size Mode",
        description="Choose the font size in Blender and in Armory with the Canvas font-mode patch",
        items=[
            ('THEME', "Use Theme", "Use the active Zui theme's font size", 0),
            ('FIXED', "Fixed Size", "Use a font size in pixels", 1),
            ('HEIGHT', "Scale with Height", "Use 72% of the element height", 2),
        ],
        get=get_font_mode, set=set_font_mode,
    )
    preview_font_override: BoolProperty(name='Custom Preview Font Size', description='Blender preview only; Armory Canvas JSON has no verified per-element font size field', default=False, update=mark_tree_dirty)
    size_limits_expanded: BoolProperty(default=False, options={'SKIP_SAVE'})
    margin_options_expanded: BoolProperty(default=False, options={'SKIP_SAVE'})
    show_child_margin_guide: BoolProperty(
        name="Show Margin Guide", description="Experimental viewport outline of the area available to children",
        default=False, options={'SKIP_SAVE'})
    tooltip_options_expanded: BoolProperty(default=False, options={'SKIP_SAVE'})
    custom_fonts_expanded: BoolProperty(default=False, options={'SKIP_SAVE'})
    legacy_font_expanded: BoolProperty(default=False, options={'SKIP_SAVE'})
    tooltip_text_color: FloatVectorProperty(name="Text Color", subtype='COLOR', size=4, min=0, max=1,
        get=lambda node: node.get('tooltip_text_color', canvas_theme_color(node.id_data, 'TEXT_COL')),
        set=lambda node, value: node.__setitem__('tooltip_text_color', tuple(value)),
        update=mark_tree_dirty)
    tooltip_text_size: IntProperty(name="Text Size", default=12, min=0, max=256,
        description="Tooltip font size in pixels. Zero follows the theme", update=mark_tree_dirty)
    tooltip_image_size: IntProperty(name="Image Size", default=150, min=1, max=2048,
        description="Maximum tooltip image width or height in pixels", update=mark_tree_dirty)
    font_source: EnumProperty(name="Font Source", items=[
        ('THEME', "Theme Font", "", 0), ('CUSTOM', "Custom Font", "", 1),
    ], get=canvas_font_source_get, set=canvas_font_source_set)
    custom_font_regular: PointerProperty(type=bpy.types.VectorFont, update=mark_tree_dirty)
    custom_font_bold: PointerProperty(type=bpy.types.VectorFont, update=mark_tree_dirty)
    custom_font_italic: PointerProperty(type=bpy.types.VectorFont, update=mark_tree_dirty)
    custom_font_bold_italic: PointerProperty(type=bpy.types.VectorFont, update=mark_tree_dirty)
    font_style: EnumProperty(name="Font Style", items=[
        ('REGULAR', "Regular", ""), ('BOLD', "Bold", ""), ('ITALIC', "Italic", ""),
        ('BOLD_ITALIC', "Bold Italic", ""),
    ], default='REGULAR', update=mark_tree_dirty)
    container_ui: EnumProperty(name="Container", items=[
        ('DEFAULT', "Empty", ""), ('WINDOW', "Floating Window", ""), ('MODAL', "Modal Dialog", ""),
        ('LIST', "Selectable List", ""), ('SPLIT', "Split Panel", ""),
    ], default='DEFAULT', update=mark_tree_dirty)
    preview_drag_enabled: BoolProperty(name="Draggable",
        description="Move this element by dragging in Preview", update=mark_tree_dirty,
        get=lambda node: bool(node.get('preview_drag_enabled', node.armory_type == '3' and node.container_ui == 'WINDOW')),
        set=lambda node, value: node.__setitem__('preview_drag_enabled', bool(value)))
    top_bar_height: IntProperty(
        name="Height", description="Height of the title bar in canvas pixels", min=1, soft_max=256,
        get=lambda node: node.get('top_bar_height', 32) if canvas_has_window_title(node) else node.height,
        set=set_canvas_top_bar_height, update=mark_tree_dirty,
    )
    use_top_bar_base: BoolProperty(name="Base", update=mark_tree_dirty)
    top_bar_base: FloatVectorProperty(name="Base", subtype='COLOR', size=4, min=0, max=1,
                                       default=(.22, .24, .28, 1), update=mark_tree_dirty)
    modal_backdrop_enabled: BoolProperty(name="Backdrop", default=True, update=mark_tree_dirty)
    use_modal_backdrop_color: BoolProperty(name="Custom Tint", update=mark_tree_dirty)
    modal_backdrop_color: FloatVectorProperty(name="Backdrop Tint", subtype='COLOR', size=4, min=0, max=1,
                                              default=(0, 0, 0, .45), update=mark_tree_dirty)
    layer_scale_mode: EnumProperty(name="UI Scale Mode", items=[
        ('NONE', "None", "Use the existing canvas units"),
        ('CONSTANT', "Constant Pixel Size", "Apply one fixed scale factor"),
        ('SCREEN', "Scale With Screen Size", "Scale from a reference resolution"),
        ('PHYSICAL', "Constant Physical Size", "Scale physical units using the configured DPI"),
        ('ENTIRE', "Scale Entire Layout", "Fit and center the reference layout as one uniformly scaled layer"),
    ], default='NONE', update=mark_tree_dirty)
    layer_scale_factor: FloatProperty(name="Scale Factor", min=.01, default=1, update=mark_tree_dirty)
    layer_reference_size: IntVectorProperty(name="Reference Resolution", size=2, min=1,
        default=(1920, 1080), update=mark_tree_dirty)
    layer_screen_match: EnumProperty(name="Screen Match Mode", items=[
        ('MATCH', "Match Width or Height", ""), ('EXPAND', "Expand", ""), ('SHRINK', "Shrink", ""),
    ], default='MATCH', update=mark_tree_dirty)
    layer_size_match: FloatProperty(name="Match (Width → Height)", subtype='FACTOR', min=0, max=1,
        default=.5, update=mark_tree_dirty)
    layer_physical_unit: EnumProperty(name="Physical Unit", items=[
        ('POINTS', "Points", ""), ('PICAS', "Picas", ""), ('INCHES', "Inches", ""),
        ('CM', "Centimeters", ""), ('MM', "Millimeters", ""),
    ], default='POINTS', update=mark_tree_dirty)
    layer_screen_dpi: FloatProperty(name="Screen DPI", description="Zero uses the fallback DPI",
        min=0, default=0, update=mark_tree_dirty)
    layer_fallback_dpi: FloatProperty(name="Fallback Screen DPI", min=1, default=96, update=mark_tree_dirty)

    guide_layer: BoolProperty(
        name="Guide", description="Keep this layer and its contents in the editor only",
        default=False, update=mark_tree_dirty)
    canvas_layer: BoolProperty(name="Layer", description="Organize elements in a full-canvas layer",
                               get=lambda node: bool(node.get('canvas_layer', False)),
                               set=set_canvas_layer, update=mark_tree_dirty)
    block_pointer_behind: BoolProperty(name="Block Pointer Behind", update=mark_tree_dirty)
    mouse_filter: EnumProperty(name="Mouse Filter", items=[
        ('PASS', "Pass", "Receive input when interactive; let unhandled input continue", 0),
        ('STOP', "Stop", "Receive input and block elements underneath", 1),
        ('IGNORE', "Ignore", "Skip pointer input and let it reach elements underneath", 2),
    ], get=lambda node: int(node.get('mouse_filter', 1 if node.block_pointer_behind else 0)),
       set=lambda node, value: node.__setitem__('mouse_filter', value), update=mark_tree_dirty)
    component_override_text: BoolProperty(name="Override Component Text", default=False)
    component_override_style: BoolProperty(name="Override Component Style", default=False)
    navigation_default: BoolProperty(name="Default Menu Focus", default=False, update=mark_tree_dirty)
    game_data_key: StringProperty(name="Game Data Key", update=mark_tree_dirty)
    navigation_focus_event: StringProperty(name="Focus Gained Event", update=mark_tree_dirty)
    navigation_blur_event: StringProperty(name="Focus Lost Event", update=mark_tree_dirty)
    navigation_cancel_event: StringProperty(name="Cancel Event", update=mark_tree_dirty)
    navigation_skip: BoolProperty(name="Skip Menu Navigation", default=False, update=mark_tree_dirty)
    button_theme_variant: StringProperty(
        name="Button Theme Variant",
        description="Use this named canvas theme for button colors before applying local overrides",
        update=mark_tree_dirty)
    click_action: EnumProperty(name="On Click", items=CANVAS_CLICK_ACTIONS, update=mark_tree_dirty)
    click_target: StringProperty(name="Target", update=mark_tree_dirty)
    click_additional_targets: CollectionProperty(type=ArmoryCanvasClickTarget)
    click_show_target: StringProperty(options={'HIDDEN'})
    click_behaviors: CollectionProperty(type=ArmoryCanvasClickBehavior)
    dialog_role: EnumProperty(name="Dialog Text", items=[
        ('NONE', "None", ""), ('TITLE', "Title", ""), ('MESSAGE', "Message", ""),
    ], update=mark_tree_dirty)
    dialog_title: StringProperty(name="Title", update=mark_tree_dirty)
    dialog_message: StringProperty(name="Message", update=mark_tree_dirty)
    dialog_event: StringProperty(name="Confirm Event", update=mark_tree_dirty)
    popup_menu: BoolProperty(name="Popup Menu", default=False, update=mark_tree_dirty)
    text_source: PointerProperty(name="Text Editor Source", type=bpy.types.Text, update=mark_tree_dirty)
    multiline: BoolProperty(name="Multiline", default=False, update=mark_tree_dirty)
    multiline_text: StringProperty(
        name="Text", description=r"Use \n for a line break and \\ for a literal backslash",
        get=get_multiline_text, set=set_multiline_text,
    )
    use_local_padding: BoolProperty(
        name="Custom Padding", default=False, update=mark_tree_dirty,
    )
    padding_mode: EnumProperty(
        name="Padding",
        items=[('THEME', "Use Theme", "Use the active theme padding", 0),
               ('FIXED', "Custom", "Use this element's padding", 1)],
        get=lambda node: int(node.use_local_padding),
        set=lambda node, value: setattr(node, 'use_local_padding', value == 1),
    )
    text_offset: IntProperty(
        name="Fixed Padding",
        description="Horizontal text inset in pixels for left or right alignment",
        default=8, min=0, max=256,
        update=mark_tree_dirty
    )

    keep_aspect_ratio: BoolProperty(
        name="Keep Aspect Ratio",
        description="Maintain image aspect ratio when scaling and rendering instead of distorting",
        default=False,
        update=on_keep_aspect_update
    )

    # Unified Asset Properties
    button_image_path: StringProperty(name="Background Image", subtype='FILE_PATH', update=update_button_image)
    button_image: PointerProperty(type=bpy.types.Image, options={'HIDDEN'})
    asset_image: PointerProperty(type=bpy.types.Image, options={'HIDDEN'})
    asset_name: StringProperty(name="Asset Name", default="", update=mark_tree_dirty)
    asset_path: StringProperty(
        name="Asset Path",
        description="Unified path to font or image file",
        subtype='NONE',
        default="../../Sources/",
        update=on_asset_path_update
    )
    asset_type: EnumProperty(
        name="Asset Type",
        items=[
            ('NONE', "None", "No asset assigned"),
            ('IMAGE', "Image", "Image texture or sprite"),
            ('FONT', "Font", "Typography font file"),
        ],
        default='NONE',
        update=mark_tree_dirty
    )

    # Preview-only interaction values: do not add unsupported fields to Armory JSON.
    slider_style: EnumProperty(name="Slider Style", items=[
        ('THUMB', "Track and Thumb", "Show a thumb on a narrow track"),
        ('BAR', "Progress Bar", "Show the label inside an interactive filled bar"),
    ], default='THUMB', update=mark_tree_dirty)
    interactible: BoolProperty(
        name="Interactible", description="Allow pointer input to change this value",
        get=lambda node: bool(node.get("interactible", node.armory_type == '9')),
        set=lambda node, value: node.__setitem__("interactible", value),
        update=mark_tree_dirty,
    )
    slider_minimum: FloatProperty(name="Minimum", default=0, update=mark_tree_dirty)
    slider_maximum: FloatProperty(name="Maximum", default=100, update=mark_tree_dirty)
    slider_step: FloatProperty(name="Step", default=0, min=0, update=mark_tree_dirty)
    slider_show_value: BoolProperty(name="Show Value", default=False, update=mark_tree_dirty)
    preview_slider_value: FloatProperty(name="Preview Slider Value", default=0.5, min=0.0, max=1.0,
                                        update=mark_tree_dirty)
    slider_value: FloatProperty(
        name="Value", precision=2,
        get=lambda node: canvas_slider_number(node, node.preview_slider_value),
        set=lambda node, value: setattr(node, 'preview_slider_value', canvas_slider_fraction(node, value)),
    )
    slider_show_percentage: BoolProperty(name="Show Percentage", default=True, update=mark_tree_dirty)
    opacity: FloatProperty(name="Opacity", subtype='FACTOR', min=0, max=1, default=1, update=mark_tree_dirty)
    text_rotation: FloatProperty(name="Rotation", subtype='ANGLE', default=0, update=mark_tree_dirty)
    progress_show_value: BoolProperty(name="Value", default=False, update=mark_tree_dirty)
    progress_show_percentage: BoolProperty(
        name="Percentage", default=True,
        get=lambda node: bool(node.get("progress_show_percentage", not node.text_content)),
        set=lambda node, value: node.__setitem__("progress_show_percentage", value),
        update=mark_tree_dirty,
    )
    progress_text_outside: BoolProperty(name="Outside", default=False, update=mark_tree_dirty)
    progress_value_outside: BoolProperty(name="Value Outside", default=False, update=mark_tree_dirty)
    slider_value_outside: BoolProperty(name="Value Outside", default=False, update=mark_tree_dirty)
    slider_text_outside: BoolProperty(name="Text Outside", default=False, update=mark_tree_dirty)
    use_slider_thumb_color: BoolProperty(name="Thumb Color", default=False, update=mark_tree_dirty)
    slider_thumb_color: FloatVectorProperty(
        name="Thumb Color", subtype='COLOR', size=4, default=(1, 1, 1, 1),
        min=0, max=1, update=mark_tree_dirty,
    )
    simulation_state: EnumProperty(
        name="State", items=[('NORMAL', "Normal", ""), ('HOVER', "Hover", ""),
                              ('PRESSED', "Pressed", "")],
        default='NORMAL', update=mark_tree_dirty,
    )
    simulation_focus: BoolProperty(name="Focused", default=False, update=mark_tree_dirty)
    preview_checked: BoolProperty(name="Preview Checked", default=False)
    radio_rect_state_style: EnumProperty(
        name="State Display", items=[
            ('OUTLINE', "Outline", "Show state color on the outline"),
            ('FILL', "Fill", "Show state color across the radio button"),
        ], default='OUTLINE', update=mark_tree_dirty,
    )
    radio_style: EnumProperty(name="Radio Style", items=[
        ('RECT', "Rect", "Fill the radio element with a rectangle"),
        ('DOT', "Dot", "Use a circular radio indicator beside the label"),
    ], default='RECT', update=mark_tree_dirty)
    empty_outline_override: BoolProperty(name="Dash Color Override", default=False, update=mark_tree_dirty)
    empty_outline_color: FloatVectorProperty(name="Dash Color", subtype='COLOR', size=4,
                                             default=(.8, .8, .8, 1), min=0, max=1, update=mark_tree_dirty)
    preview_radio_selected: BoolProperty(name="Preview Radio Selected", default=False)
    use_combo_select_override: BoolProperty(
        name="Select", update=mark_tree_dirty,
        get=lambda node: bool(node.get('use_combo_select_override', 'combo_select_color' in node)),
        set=lambda node, value: node.__setitem__('use_combo_select_override', bool(value)),
    )
    combo_select_color: FloatVectorProperty(
        name="Select Color", subtype='COLOR', size=4, min=0, max=1,
        get=lambda node: tuple(node.get('combo_select_color', canvas_theme_color(node.id_data, 'ACCENT_SELECT_COL'))),
        set=lambda node, value: node.__setitem__('combo_select_color', list(value)),
        update=mark_tree_dirty,
    )
    preview_combo_items: StringProperty(name="Preview Combo Options", default="Select Option - Option 2 - Option 3", description="Separate options with a dash followed by a space", update=on_preview_combo_items_update)
    preview_combo_open: BoolProperty(name="Show Dropdown", default=False, description="Display the combo options in the visual canvas; preview only")
    preview_combo_index: IntProperty(name="Preview Selected Index", default=0, min=0, update=on_preview_combo_index_update)
    preview_key_hover: BoolProperty(name="Preview Hover", default=False)
    preview_input_text: StringProperty(name="Preview Input Text", default="")

    progress_at: IntProperty(
        name="Progress",
        description="Current progress value",
        default=50, min=0, max=1000000,
        update=on_progress_value_update
    )
    progress_total: IntProperty(
        name="Total Progress",
        description="Maximum progress value",
        default=100, min=1, max=1000000,
        update=on_progress_total_update
    )
    strength: FloatProperty(
        name="Thickness",
        description="Line or ring stroke thickness in pixels",
        default=2.0, min=0.5, max=128.0,
        update=mark_tree_dirty
    )

    alignment: EnumProperty(
        name="Text Align",
        items=[('0', "Left", ""), ('1', "Center", ""), ('2', "Right", "")],
        default='0',
        update=mark_tree_dirty
    )
    text_vertical_align: EnumProperty(
        name="Vertical Text Align",
        items=[('TOP', "Top", ""), ('MIDDLE', "Middle", ""), ('BOTTOM', "Bottom", "")],
        default='MIDDLE', update=mark_tree_dirty,
    )
    pivot: FloatVectorProperty(name="Pivot", size=2, default=(.5, .5), min=0, max=1, update=mark_tree_dirty)
    anchor: EnumProperty(
        name="Anchor",
        items=CANVAS_ANCHOR_ITEMS,
        default='0',
        update=mark_tree_dirty
    )

    use_end_color: BoolProperty(name="Base Button Color", update=mark_tree_dirty)
    end_color: FloatVectorProperty(name="Base Button Color", subtype="COLOR", size=4, default=(0.22, 0.24, 0.28, 1), min=0, max=1, update=mark_tree_dirty)
    use_element_color: BoolProperty(name="Base / BG Color", default=False, update=mark_tree_dirty)
    element_color: FloatVectorProperty(
        name="Color", subtype='COLOR', size=4,
        default=(0.22, 0.24, 0.28, 1.0), min=0.0, max=1.0, update=mark_tree_dirty
    )

    progress_fill_text_mode: EnumProperty(
        name="Text Color Over Fill",
        items=[('OFF', "Off", "Use the regular label color"),
               ('THEME', "Theme", "Use the theme button text color when the fill reaches the label"),
               ('CUSTOM', "Custom", "Use a custom color when the fill reaches the label")],
        get=lambda self: self.get('progress_fill_text_mode',
                                  2 if self.is_property_set('progress_covered_text_color') else 1),
        set=lambda self, value: self.__setitem__('progress_fill_text_mode', value),
        update=mark_tree_dirty,
    )
    progress_covered_text_color: FloatVectorProperty(
        name="Text Color Over Fill", subtype='COLOR', size=4,
        default=(.04, .04, .04, 1), min=0, max=1, update=mark_tree_dirty,
    )
    use_progress_color: BoolProperty(name="Progress Color", default=False, update=mark_tree_dirty)
    color_progress: FloatVectorProperty(
        name="Progress Color", subtype='COLOR', size=4,
        default=(0.15, 0.65, 0.95, 1.0), min=0.0, max=1.0, update=mark_tree_dirty
    )

    use_text_override: BoolProperty(
        name="Text", update=mark_tree_dirty,
        get=lambda node: bool(node.get('use_text_override', node.use_custom_button_states)),
        set=lambda node, value: node.__setitem__('use_text_override', bool(value)),
    )
    use_hover_override: BoolProperty(
        name="On Hover", update=mark_tree_dirty,
        get=lambda node: bool(node.get('use_hover_override', node.use_custom_button_states)),
        set=lambda node, value: node.__setitem__('use_hover_override', bool(value)),
    )
    use_press_override: BoolProperty(
        name="On Press", update=mark_tree_dirty,
        get=lambda node: bool(node.get('use_press_override', node.use_custom_button_states)),
        set=lambda node, value: node.__setitem__('use_press_override', bool(value)),
    )
    use_custom_button_states: BoolProperty(name="Button Text/Hover/Press", default=False, update=mark_tree_dirty)
    color_text: FloatVectorProperty(
        name="Text Color", subtype='COLOR', size=4,
        default=(1.0, 0.95, 0.8, 1.0), min=0.0, max=1.0, update=mark_tree_dirty
    )
    color_hover: FloatVectorProperty(
        name="Hover Color", subtype='COLOR', size=4,
        default=(0.7, 0.6, 0.0, 1.0), min=0.0, max=1.0, update=mark_tree_dirty
    )
    color_press: FloatVectorProperty(
        name="Press Color", subtype='COLOR', size=4,
        default=(0.0, 0.4, 0.95, 1.0), min=0.0, max=1.0, update=mark_tree_dirty
    )

    def apply_default_group_color(self, ntree):
        if not isinstance(ntree, ArmoryCanvasTree):
            return
        group_map = {
            'BASIC':    ntree.node_color_basic,
            'BUTTONS':  ntree.node_color_buttons,
            'INPUTS':   ntree.node_color_inputs,
            'SHAPES':   ntree.node_color_shapes,
            'PROGRESS': ntree.node_color_progress,
        }
        if ntree.color_code_nodes and self.node_group_category in group_map:
            self.use_custom_color = True
            self.color = tuple(group_map[self.node_group_category])

    def copy(self, source):
        self.pop('_armory_canvas_original_element', None)
        self.pop('_armory_canvas_id', None)

    def init(self, context):
        self.armory_type = self.default_armory_type
        self.element_name = self.bl_label
        self.hide = True
        self.inputs.new('ArmoryCanvasSocketType', "Children").link_limit = 4095
        self.outputs.new('ArmoryCanvasSocketType', "Parent").link_limit = 1

        ntree = self.id_data
        if isinstance(ntree, ArmoryCanvasTree):
            self.apply_default_group_color(ntree)
            if canvas_node_boxes_hidden(ntree):
                set_canvas_node_box_location(self, self.location)
            for n in ntree.nodes:
                if isinstance(n, ArmoryCanvasNodeBase) and n != self:
                    n.z_order += 1
            self.z_order = 0
            ntree.nodes.active = self
            for other in ntree.nodes:
                other.select = (other == self)
            sync_active_element_index(ntree, self)

        mark_tree_dirty(self, context)

    def free(self):
        ntree = self.id_data
        mark_tree_dirty(self, bpy.context)
        if isinstance(ntree, ArmoryCanvasTree):
            remaining = [n for n in get_ordered_canvas_nodes(ntree) if n != self]
            if remaining:
                next_active = ntree.nodes.active if (ntree.nodes.active in remaining) else remaining[0]
                ntree.nodes.active = next_active
                sync_active_element_index(ntree, next_active)
            else:
                ntree.active_element_index = 0

    def is_effectively_visible(self, parent_of=get_parent_node):
        tree = self.id_data
        if tree.as_pointer() not in _canvas_simulations:
            layer = canvas_artboard_edit_layer(tree)
            if layer is not None:
                return canvas_artboard_edit_visible(self, layer, parent_of)
            isolated = _canvas_visibility_isolation.get(tree.session_uid)
            if isolated is not None:
                return self.as_pointer() in isolated
        if not canvas_preview_node_visible(self):
            return False
        visited = {self}
        curr = parent_of(self)
        while curr is not None and curr not in visited:
            if not canvas_preview_node_visible(curr):
                return False
            if self.id_data.as_pointer() in _canvas_simulations and curr.armory_type == '2':
                if (curr.popup_menu or curr.header_behavior == 'PANEL') and not simulation_value(curr, 'expanded', curr.panel_open):
                    return False
                if curr.header_behavior == 'TAB':
                    group = parent_of(curr)
                    if group and group.armory_type == '3' and group.tab_group and not canvas_header_selected(curr):
                        return False
            visited.add(curr)
            curr = parent_of(curr)
        return True

    def draw_buttons_ext(self, context, layout):
        self.draw_element_properties(context, layout)

    def draw_element_properties(self, context, layout, *, compact_popup=False):
        ntree = self.id_data

        def section(idname, label, *, default_closed=False):
            if compact_popup:
                idname = f"element_popup_{idname}"
            return draw_builtin_subpanel(layout, idname, label, default_closed=compact_popup or default_closed)

        main = section("main", "Main Properties") if compact_popup else layout.box()
        if main is not None:
            if not compact_popup:
                main.label(text="Main Properties")
            main.prop(self, "visible_element_type")
            row = main.row(align=True)
            row.prop(self, "element_name")
            row.prop(self, "selectable", text="", icon='RESTRICT_SELECT_OFF' if self.selectable else 'RESTRICT_SELECT_ON')
            row.prop(self, "visible", text="", icon='HIDE_OFF' if self.visible else 'HIDE_ON')
            if self.armory_type == '3' and get_parent_node(self) is None:
                main.prop(self, "canvas_layer")
            if canvas_is_layer(self):
                main.prop(self, "guide_layer", toggle=True)
                main.label(text="Editor Only" if self.guide_layer else "Follows Canvas", icon='LOCKED')
        if canvas_is_layer(self):
            scaler = section("canvas_layer_scaler", "Canvas Scaler")
            if scaler is not None:
                scaler.prop(self, "layer_scale_mode")
                if self.layer_scale_mode == 'CONSTANT':
                    scaler.prop(self, "layer_scale_factor")
                elif self.layer_scale_mode in {'SCREEN', 'ENTIRE'}:
                    draw_canvas_pair(scaler, self, "layer_reference_size", "Reference Resolution", ("Width", "Height"))
                    if self.layer_scale_mode == 'SCREEN':
                        scaler.prop(self, "layer_screen_match")
                        if self.layer_screen_match == 'MATCH':
                            scaler.prop(self, "layer_size_match", slider=True)
                    else:
                        scaler.label(text="Fit · Center · Base layout")
                elif self.layer_scale_mode == 'PHYSICAL':
                    scaler.prop(self, "layer_physical_unit")
                    scaler.prop(self, "layer_screen_dpi")
                    scaler.prop(self, "layer_fallback_dpi")
                if self.layer_scale_mode != 'NONE':
                    scaler.label(text=f"Effective Scale  {canvas_layer_scaler(self):.3g}×")
            return
        if self.get('_component_instance'):
            component = section("canvas_linked_component", "Linked Component", default_closed=True)
            if component is not None:
                component.prop(self, "component_override_text")
                component.prop(self, "component_override_style")
                component.operator("node.armory_canvas_refresh_component").node_name = self.name
        script = section("script", "Script") if compact_popup else layout.box()
        if script is not None:
            if not compact_popup:
                script.label(text="Script")
            script.prop(self, "event_name")

        parent = get_parent_node(self)
        t_int = int(self.armory_type)
        is_container = t_int in LAYOUT_CONTAINER_TYPES
        position = section("canvas_node_position", "Transform")
        if position is not None:
            parent_row = position.row(align=True)
            parent_row.operator_context = 'INVOKE_DEFAULT'
            parent_row.label(text="Parent")
            parent_row.operator("node.armory_canvas_search_parent",
                                text=parent.element_name if parent else "Canvas Root",
                                icon='VIEWZOOM').source = self.name
            position.context_pointer_set("canvas_element", self)
            manual_position = position.column(align=True)
            manual_position.enabled = not self.visible or active_layout_parent(self) is None
            manual_position.popover(panel="NODE_PT_armory_canvas_anchor_presets", text="Anchor Presets")
            row = manual_position.row(align=True)
            coords = row.row(align=True)
            coords.enabled = not canvas_position_locked(self)
            coords.prop(self, "pos_x")
            coords.prop(self, "pos_y")
            lock = row.row(align=True)
            lock.enabled = locked_group_for(self) is None
            lock.prop(self, "group_locked", text="", icon='LOCKED' if canvas_position_locked(self) else 'UNLOCKED')
            position.prop(self, "rotation")
            draw_canvas_pair(position, self, "pivot", "Pivot", ("X", "Y"))
            offset = position.box()
            offset.prop(self, "offset_transform_expanded", text="Transform Offset", emboss=False,
                        icon='TRIA_DOWN' if self.offset_transform_expanded else 'TRIA_RIGHT')
            if self.offset_transform_expanded:
                draw_canvas_pair(offset, self, "offset_position", "Position", ("X", "Y"))
                offset.prop(self, "offset_rotation", text="Rotation")
                draw_canvas_pair(offset, self, "offset_scale_xy", "Scale", ("X", "Y"))
                offset.prop(self, "offset_visual_only")

        layout_section = section("canvas_node_layout", "Layout")
        if layout_section is not None:
            draw_canvas_responsive_layout(layout_section, self, is_container)
            sizing = layout_section.box()
            sizing.label(text="This Element")
            if (parent is None or int(parent.armory_type) not in LAYOUT_CONTAINER_TYPES
                    or canvas_is_layer(parent) or parent.radio_layout_mode == 'NONE'):
                sizing.label(text="Layout Mode · Anchored")
            managed = active_layout_parent(self)
            for axis, (prop, label) in enumerate((("size_mode_x", "Width Mode"), ("size_mode_y", "Height Mode"))):
                if managed is None or (
                        managed.layout_control_size[axis] and managed.radio_layout_mode != 'GRID'
                        and not (managed.layout_proportional or managed.layout_weighted
                                 or managed.layout_use_child_scale or managed.layout_force_expand[axis])):
                    sizing.prop(self, prop, text=label)
            dimensions = sizing.row(align=True)
            for axis, editable in zip(("width", "height"), canvas_resize_axes(self)):
                field = dimensions.row(align=True)
                field.enabled = editable
                preferred = canvas_layout_preferred(self, axis)
                base_size = self.get(axis, _RESPONSIVE_FIELDS[axis][1])
                stretch = canvas_layout_stretch(self) != self.get('_stretch_mode', 0)
                if preferred != base_size or stretch:
                    field.prop(self, 'responsive_base_' + axis)
                elif t_int == 1 and self.keep_aspect_ratio and not self.slice_enabled and all(canvas_resize_axes(self)):
                    field.prop(self, 'locked_image_' + axis)
                else:
                    field.prop(self, axis)

            limits = self.draw_property_disclosure(sizing, "size_limits_expanded", "Size Limits")
            if limits is not None:
                draw_canvas_pair(limits, self, "min_size", "Minimum Size", ('Width', 'Height'))
                draw_canvas_pair(limits, self, "max_size", "Maximum Size", ('Width', 'Height'))
            if self.stretch_mode != 'NONE' and active_layout_parent(self) is None:
                sizing.context_pointer_set("canvas_element", self)
                sizing.operator("node.armory_canvas_fit_stretch")
            if (parent is not None and int(parent.armory_type) in LAYOUT_CONTAINER_TYPES
                    and not canvas_is_layer(parent) and parent.radio_layout_mode != 'NONE'):
                sizing.prop(self, "layout_mode")
                if not self.ignore_parent_layout:
                    sizing.label(text="Parent controls position and may control size", icon='INFO')
                margin = sizing.column(align=True)
                margin.enabled = not self.ignore_parent_layout
                margin.label(text="Margin in Parent Layout")
                for index, label in enumerate(("Left", "Right", "Top", "Bottom")):
                    margin.prop(self, "layout_margin", index=index, text=label)

            if is_container or node_has_children(self):
                children = layout_section.box()
                children.label(text="Children")
                if is_container:
                    self.draw_child_layout(children)
                bounds = self.draw_property_disclosure(children, "margin_options_expanded", "Child Bounds")
                if bounds is not None:
                    bounds.prop(self, "limit_child_margin")
                    if self.limit_child_margin:
                        for index, label in enumerate(("Left", "Right", "Top", "Bottom")):
                            bounds.prop(self, "child_margin", index=index, text=label)
                        bounds.prop(self, "show_child_margin_guide", toggle=True, icon='EXPERIMENTAL')

        tabs = section("canvas_node_tabs", "Tabs", default_closed=True)
        if tabs is not None:
            if is_container:
                tabs.prop(self, "tab_group", text="Act as Tab Group")
                if self.tab_group:
                    tabs.prop(self, "tab_initial_index")
            assignment = tabs.box()
            assignment.label(text="Show With Tab")
            assignment.prop(self, "tab_group_selector", text="Tab Group")
            tab = assignment.row()
            tab.enabled = canvas_content_tab_group(self) is not None
            tab.prop(self, "tab_visibility_selector", text="Tab")
            if self.visible_with_tab and canvas_content_tab(self) is None:
                assignment.label(text="Choose a Tab in a Tab Group", icon='INFO')

        specific = section("canvas_node_properties", "Properties")
        if specific is not None:
            if t_int in TEXT_CAPABLE_TYPES or canvas_has_window_title(self):
                draw_canvas_text_field(specific, self, t_int == 20 or
                                       (t_int == 0 and (self.multiline or self.wrap_text)))
                if t_int == 0:
                    specific.prop(self, "multiline")
                    specific.prop(self, "wrap_text")
                    if self.wrap_text:
                        specific.prop(self, "wrap_width")
            if t_int in {2, 6}:
                specific.prop(self, "button_variant" if t_int == 2 else "check_variant")
            if t_int == 2 and self.control_variant != 'STEPPER':
                specific.prop(self, "header_behavior")
                specific.prop(self, "popup_menu")
                if self.popup_menu or self.header_behavior == 'TAB':
                    specific.prop(self, "preview_drag_enabled")
                if self.popup_menu or self.header_behavior == 'PANEL':
                    specific.prop(self, "panel_open")
            if t_int == 2 and self.control_variant == 'STEPPER':
                for prop in ('step_min', 'step_max', 'step_amount'):
                    specific.prop(self, prop)
            element_label = next((label for key, label, _, _ in VISIBLE_ELEMENT_TYPE_ITEMS
                                  if key == self.visible_element_type), self.bl_label)
            specific.label(text=f"Element Type: {element_label}")
            if t_int in LAYOUT_CONTAINER_TYPES:
                specific.prop(self, "container_ui")
                if self.container_ui in {'WINDOW', 'LIST'}:
                    specific.prop(self, "preview_drag_enabled")
                group = specific
                axes = group.row(align=True)
                for i, label in enumerate(("Horizontal Scroll", "Vertical Scroll")):
                    axes.prop(self, "scroll_axes", index=i, text=label, toggle=True)
                if any(self.scroll_axes):
                    draw_canvas_pair(group, self, "scroll_content", "Content Size", ('Width', 'Height'))
                    draw_canvas_pair(group, self, "preview_scroll", "Preview Offset", ('X', 'Y'))
                    scroll = group.box()
                    draw_canvas_pair(scroll, self, "scroll_bar_size", "Scrollbar", ("Vertical Width", "Horizontal Height"))
                    self.draw_paint(scroll, "scroll_bar_color")
                    self.draw_paint(scroll, "scroll_track_color")
            if parent and parent.armory_type == '3' and parent.layout_weighted:
                specific.prop(self, "layout_weight")
            if t_int == 9:
                specific.prop(self, "slider_style")
                specific.prop(self, "slider_minimum")
                specific.prop(self, "slider_maximum")
                specific.prop(self, "slider_step")
                if not self.interactible:
                    specific.prop(self, "slider_value")
                row = specific.row(align=True)
                row.prop(self, "slider_show_value")
                if self.slider_style == 'BAR':
                    row.prop(self, "slider_show_percentage", text="Percentage")
                    row = specific.row(align=True)
                    row.prop(self, "slider_text_outside")
                    row.prop(self, "slider_value_outside")
            if t_int in {18, 19}:
                col_prog = specific.column(align=True)
                col_prog.prop(self, "progress_total", text="Maximum (Minimum = 0)")
                col_prog.prop(self, "progress_at", text="Progress")
                specific.label(text="Show")
                row = specific.row(align=True)
                row.prop(self, "progress_show_value")
                row.prop(self, "progress_show_percentage")
                specific.label(text="Text")
                row = specific.row(align=True)
                row.prop(self, "progress_text_outside")
                row.prop(self, "progress_value_outside")
                col_prog.label(text=f"Range: 0 - {self.progress_total}  |  {min(self.progress_at, self.progress_total) / max(1, self.progress_total):.0%}")

            if t_int == 7:
                specific.prop(self, "radio_style")
                if self.radio_style == 'RECT':
                    specific.row(align=True).prop(self, "radio_rect_state_style", expand=True)
            if t_int == 8:
                specific.prop(self, "preview_combo_items", text="Options")
                specific.label(text="Example: -01- 02- 03")
            if t_int == 1:
                self.draw_asset_settings(specific, "Image")
                draw_canvas_web_image_button(specific, self, 'IMAGE')
                self.draw_slice_settings(specific)
                if not self.slice_enabled:
                    specific.prop(self, "keep_aspect_ratio")
            self.draw_tooltip_options(specific)
            if t_int == 2 and self.control_variant != 'STEPPER':
                row = specific.row(align=True)
                row.context_pointer_set("node", self)
                row.prop(self, "button_image_path")
                row.operator("ui_canvas.select_asset", text="", icon='FILEBROWSER').button_background = True
                draw_canvas_web_image_button(specific, self, 'BUTTON')
                if self.button_image_path or self.button_image:
                    self.draw_slice_settings(specific)

        if t_int in CANVAS_DISABLED_TYPES:
            simulation = section("canvas_node_simulation", "Simulation")
            if simulation is not None:
                self.draw_node_simulation(simulation, t_int)
        if t_int in TEXT_CAPABLE_TYPES or canvas_has_window_title(self):
            typography = section("canvas_node_typography", "Typography")
            if typography is not None:
                self.draw_typography(typography)
        interaction = section("canvas_node_interaction", "Interaction", default_closed=True)
        if interaction is not None:
            if t_int in {9, 19}:
                interaction.prop(self, "interactible", toggle=True)
            interaction.prop(self, "mouse_filter")
            if t_int in {0, 18, 19}:
                interaction.prop(self, "game_data_key")
            if ntree.menu_navigation and canvas_navigation_control(self):
                interaction.prop(self, "navigation_default")
                interaction.prop(self, "navigation_skip")
                interaction.prop(self, "navigation_focus_event")
                interaction.prop(self, "navigation_blur_event")
            if ntree.menu_navigation and t_int == 3 and self.container_ui == 'MODAL':
                interaction.prop(self, "navigation_cancel_event")
            if t_int == 0:
                interaction.prop(self, "dialog_role")
            for index, behavior in enumerate(self.click_behaviors):
                item = interaction.box()
                tools = item.row(align=True)
                tools.prop(behavior, "action")
                for operation, icon, enabled in (
                    ('UP', 'TRIA_UP', index > 0),
                    ('DOWN', 'TRIA_DOWN', index + 1 < len(self.click_behaviors)),
                    ('REMOVE', 'X', True),
                ):
                    control = tools.row(align=True)
                    control.enabled = enabled
                    op = control.operator("node.armory_canvas_edit_click_behaviors", text="", icon=icon)
                    op.source, op.index, op.operation = self.name, index, operation
                if behavior.action != 'NONE':
                    draw_canvas_interaction_targets(item, self, index)
                    if behavior.action == 'OPEN_DIALOG':
                        for prop in ("title", "message", "event"):
                            item.prop(behavior, prop)
            op = interaction.operator("node.armory_canvas_edit_click_behaviors", text="Add Action", icon='ADD')
            op.source = self.name
        style = section("canvas_node_style", "Style")
        if style is not None:
            style.prop(self, "opacity", slider=True)
            if t_int == 3:
                self.draw_container_style(style)
            else:
                self.draw_node_style(style, t_int)

    def draw_container_style(self, style):
        surface = style.box()
        surface.label(text="Surface")
        surface.prop(self, "shape_fill")
        if self.shape_fill or self.container_ui in {'WINDOW', 'MODAL', 'LIST', 'SPLIT'}:
            self.draw_style_override(surface, "use_element_color", "element_color", "Background")
        if canvas_has_window_title(self):
            self.draw_top_bar_style(surface)
            self.draw_style_override(surface, "use_text_override", "color_text")
            if self.container_ui == 'MODAL':
                surface.prop(self, "modal_backdrop_enabled")
                if self.modal_backdrop_enabled:
                    self.draw_style_override(surface, "use_modal_backdrop_color", "modal_backdrop_color")

        geometry = style.box()
        geometry.label(text="Shape and Outline")
        geometry.prop(self, "mask_children")
        self.draw_corner_radius(geometry)
        self.draw_line_settings(geometry)
        if not self.shape_fill and not self.line_enabled:
            self.draw_style_override(geometry, "empty_outline_override", "empty_outline_color", "Dash")
        self.draw_advanced_shadow(style)

    def draw_node_simulation(self, simulation, t_int):
        simulation.prop(self, "disabled")
        if canvas_has_pressed_visual(self):
            simulation.prop(self, "simulation_state")

        if t_int == 2 and self.control_variant == 'STEPPER':
            simulation.prop(self, "step_initial", text="Value")
        elif t_int == 6:
            simulation.prop(self, "switch_initial" if self.control_variant == 'SWITCH' else "preview_checked",
                            text="On" if self.control_variant == 'SWITCH' else "Checked")
        elif t_int == 7:
            simulation.prop(self, "preview_radio_selected", text="Selected")
        elif t_int == 8:
            simulation.prop(self, "preview_combo_open")
            simulation.prop(self, "preview_combo_index", text="Selected Index")
        elif t_int == 9:
            simulation.prop(self, "slider_value")
        elif t_int in INPUT_OUTLINE_TYPES:
            simulation.prop(self, "simulation_focus")
            simulation.prop(self, "preview_input_text", text="Input")

    def draw_node_style(self, layout, t_int):
        slider_bar = t_int == 9 and self.slider_style == 'BAR'
        surface = layout.box()
        surface.label(text="Surface")
        if t_int == 2 and self.control_variant != 'STEPPER':
            surface.prop(self, "button_theme_variant")
        if t_int in CANVAS_SHAPE_TYPES:
            surface.prop(self, "shape_fill")
        if t_int == 0:
            self.draw_style_override(surface, "text_background", "text_background_color", "Text Background")
        if t_int in {18, 19} or slider_bar:
            col_pcol = surface.column(align=True)
            col_pcol.prop(self, "use_progress_color", text="Progress")
            if self.use_progress_color:
                self.draw_paint(col_pcol, "color_progress", "Progress")
            if t_int == 18 or slider_bar:
                col_pcol.prop(self, "progress_fill_text_mode", text="Text Over Fill")
                if self.progress_fill_text_mode == 'CUSTOM':
                    self.draw_paint(col_pcol, "progress_covered_text_color")

        if canvas_has_top_bar(self):
            self.draw_top_bar_style(layout)
        else:
            special = t_int in {6, 7, 8, 9, 18, 19} | INPUT_OUTLINE_TYPES or (
                t_int == 2 and self.control_variant == 'STEPPER')
            bg_label = "Text" if t_int == 0 else ("Background" if special else "Base")
            surface.prop(self, "use_element_color", text="Background" if special else "Text" if t_int == 0 else "Base")
            if self.use_element_color:
                if t_int == 2 and self.control_variant != 'STEPPER':
                    self.draw_button_color(surface, "element_color", "Normal Tint" if self.button_image_path or self.button_image else "Base")
                else:
                    self.draw_paint(surface, "element_color", bg_label)

        if t_int == 8:
            self.draw_style_override(surface, "use_combo_select_override", "combo_select_color")
        if t_int == 9 and not slider_bar:
            self.draw_style_override(surface, "use_slider_thumb_color", "slider_thumb_color", "Thumb")
        if t_int == 2 and self.control_variant == 'STEPPER':
            self.draw_style_override(surface, "use_end_color", "end_color", "Base Button")
        if t_int in TEXT_OVERRIDE_TYPES:
            states = layout.box()
            states.label(text="Text and States")
            self.draw_style_override(states, "use_text_override", "color_text")
            if t_int in TEXT_HOVER_TYPES:
                self.draw_style_override(states, "use_hover_override", "color_hover")
            if t_int == 2:
                self.draw_style_override(states, "use_press_override", "color_press")

        geometry = layout.box()
        geometry.label(text="Shape and Outline")
        geometry.prop(self, "mask_children")
        if t_int == 19:
            geometry.prop(self, "strength", text="Ring Thickness")
        if slider_bar or (t_int in CANVAS_PREVIEW_RADIUS_TYPES and (t_int != 7 or self.radio_style != 'DOT')):
            self.draw_corner_radius(geometry)
        self.draw_line_settings(geometry, required=t_int in CANVAS_SHAPE_TYPES and not self.shape_fill)
        self.draw_advanced_shadow(layout)

    def draw_top_bar_style(self, layout):
        top_bar = layout.column(align=True)
        top_bar.label(text="Top Bar")
        top_bar.prop(self, "top_bar_height")
        if canvas_has_window_title(self):
            self.draw_style_override(top_bar, "use_top_bar_base", "top_bar_base")
        else:
            self.draw_style_override(top_bar, "use_element_color", "element_color", "Base")

    def draw_style_override(self, layout, toggle, swatch, label=None):
        layout.prop(self, toggle, **({"text": label} if label else {}))
        if getattr(self, toggle):
            self.draw_paint(layout, swatch, label)

    def draw_paint(self, layout, prop, label=None):
        draw_canvas_paint_controls(layout, self, prop, label or CANVAS_ELEMENT_COLOR_LABELS[prop])

    def draw_typography(self, specific):
        ntree = self.id_data
        t_int = int(self.armory_type)
        specific.row(align=True).prop(self, "font_source", expand=True)
        if self.font_source == 'CUSTOM':
            draw_canvas_theme_font(specific, self, 'custom_font_regular', "Font Regular")
            specific.prop(self, "font_style")
            variants = self.draw_property_disclosure(specific, "custom_fonts_expanded", "Font Variants")
            if variants is not None:
                for suffix, label in (('bold', "Bold"), ('italic', "Italic"), ('bold_italic', "Bold & Italic")):
                    draw_canvas_theme_font(variants, self, 'custom_font_' + suffix, label)
            if self.asset_name or self.asset_path:
                legacy = self.draw_property_disclosure(specific, "legacy_font_expanded", "Existing Font Asset")
                if legacy is not None:
                    self.draw_asset_settings(legacy, "Font")
        else:
            selected, regular = canvas_theme_font_faces(self)
            font = selected or regular
            path = canvas_current_theme(ntree).get('FONT_PATH')
            name = font.name if font else os.path.basename(path) if isinstance(path, str) and path else "Blender Default"
            specific.label(text=f"Font: {name}", icon='FONT_DATA')
            specific.prop(self, "font_style")

        row = specific.row(align=True)
        row.prop(self, "font_mode", text="Size")
        if self.font_mode == 'FIXED':
            row.prop(self, "font_size", text="")
        else:
            row.label(text=f"{canvas_node_font_size(self, ntree)} px")
        if t_int in TEXT_LAYOUT_TYPES or canvas_has_window_title(self):
            row = specific.row(align=True)
            row.prop(self, "padding_mode", text="Padding")
            if self.use_local_padding:
                row.prop(self, "text_offset", text="", slider=True)
            else:
                row.label(text=f"Theme: {canvas_text_padding(self)} px")
            draw_canvas_pair(specific, self, "text_padding_vertical", "", ("Top", "Bottom"))
        row = specific.row(align=True)
        row.prop(self, "alignment", text="Align")
        if t_int in TEXT_LAYOUT_TYPES or canvas_has_window_title(self):
            row.prop(self, "text_vertical_align", text="")
        specific.prop(self, "text_rotation")

        if t_int in {0, 20}:
            specific.prop(self, "character_spacing")
            if t_int == 20 or self.multiline or self.wrap_text:
                specific.prop(self, "line_spacing")
                specific.prop(self, "paragraph_spacing")

    def draw_child_layout(self, group):
        group.prop(self, "radio_layout_mode")
        if self.radio_layout_mode != 'NONE':
            group.prop(self, "radio_spacing")
            for index, label in enumerate(("Left", "Right", "Top", "Bottom")):
                group.prop(self, "layout_padding", index=index, text=label)
            if self.radio_layout_mode == 'GRID':
                grid = group.row(align=True)
                grid.prop(self, "grid_rows")
                grid.prop(self, "grid_columns")
                group.prop(self, "layout_child_alignment")
            else:
                group.prop(self, "layout_use_child_scale")
                proportional = group.row()
                proportional.enabled = not self.layout_use_child_scale
                proportional.prop(self, "layout_proportional")
                proportional.prop(self, "layout_weighted")
                group.prop(self, "layout_child_alignment")
                sizing_options = group.column()
                sizing_options.enabled = not self.layout_use_child_scale
                for property_name, label in (
                    ("layout_control_size", "Control Child Size"), ("layout_force_expand", "Child Force Expand")
                ):
                    options = sizing_options.column(align=True)
                    if property_name == "layout_force_expand":
                        options.enabled = not self.layout_proportional
                    options.label(text=label)
                    axis_row = options.row(align=True)
                    axis_row.prop(self, property_name, index=0, text="Width")
                    axis_row.prop(self, property_name, index=1, text="Height")
            group.prop(self, "layout_reverse")

    def draw_property_disclosure(self, layout, prop, label):
        expanded = getattr(self, prop)
        if prop in {"size_limits_expanded", "tooltip_options_expanded", "margin_options_expanded"}:
            layout = layout.box()
        layout.prop(self, prop, text=label, emboss=False, icon='TRIA_DOWN' if expanded else 'TRIA_RIGHT')
        return layout.column(align=True) if expanded else None

    def draw_tooltip_options(self, layout):
        tooltip = self.draw_property_disclosure(layout, "tooltip_options_expanded", "Tooltip")
        if tooltip is not None:
            tooltip.prop(self, "tooltip_text")
            row = tooltip.row(align=True)
            row.prop(self, "tooltip_text_size")
            self.draw_paint(tooltip, "tooltip_text_color")
            row = tooltip.row(align=True)
            row.prop(self, "tooltip_image")
            picker = row.operator("ui_canvas.select_asset", text="", icon='FILEBROWSER')
            picker.tooltip_image = True
            picker.target_node = self.name
            draw_canvas_web_image_button(tooltip, self, 'TOOLTIP')
            tooltip.prop(self, "tooltip_image_size")

    def draw_corner_radius(self, layout):
        row = layout.row(align=True)
        row.prop(self, "use_corner_radii", text="", icon='UV_VERTEXSEL', toggle=True)
        uniform = row.row(align=True)
        uniform.enabled = not self.use_corner_radii
        uniform.prop(self, "corner_radius")
        if self.use_corner_radii:
            for index, label in enumerate(("Top Left", "Top Right", "Bottom Left", "Bottom Right")):
                layout.prop(self, "corner_radii", index=index, text=label)

    def draw_slice_settings(self, layout):
        layout.prop(self, "slice_enabled", toggle=True)
        if self.slice_enabled:
            draw_canvas_pair(layout, self, "slice_borders", "Source Borders (px)", ("Left", "Right"))
            draw_canvas_pair(layout, self, "slice_borders", "", ("Top", "Bottom"), first_index=2)

    def draw_button_color(self, layout, prop, label):
        self.draw_paint(layout, prop, label)

    def draw_advanced_shadow(self, layout):
        section = draw_builtin_subpanel(layout, "canvas_advanced_effects", "Advanced Effects", default_closed=True)
        if section is not None:
            self.draw_shadow_settings(section)

    def draw_shadow_settings(self, layout):
        kind = int(self.armory_type)
        outside_text = (kind in {0, 6} or (kind == 7 and self.radio_style == 'DOT')
                        or (kind == 9 and (self.slider_style == 'THUMB' or self.slider_text_outside)))
        if kind != 0:
            layout.prop(self, "shadow_enabled")
        if outside_text:
            layout.prop(self, "outside_text_shadow")
        if (kind != 0 and self.shadow_enabled) or (outside_text and self.outside_text_shadow):
            draw_canvas_pair(layout, self, "shadow_offset", "Shadow Offset",
                             ("Left / Right", "Top / Down"))
            self.draw_paint(layout, "shadow_color", "Shadow")

    def draw_line_settings(self, layout, required=False):
        if required:
            layout.label(text="Line")
        else:
            layout.prop(self, "line_enabled")
        if required or self.line_enabled:
            line = layout.column(align=True)
            self.draw_paint(line, "line_color")
            line.prop(self, "line_thickness")
            line.prop(self, "line_position")

    def draw_asset_settings(self, layout, label):
        row = layout.row(align=True)
        row.prop(self, "asset_path", text=label)
        row.operator("ui_canvas.select_asset", text="", icon='FILEBROWSER')
        if label == "Font":
            layout.prop_search(self, "asset_name", bpy.data, "fonts", text="Font Name")
        else:
            layout.prop(self, "asset_name", text=f"{label} Name")

    def get_anchor_origin(self, ntree, visited=None, *, anchor=None):
        if visited is None:
            visited = set()

        parent_node = get_parent_node(self)
        if parent_node is not None and parent_node not in visited:
            visited.add(self)
            base_x, base_y = parent_node.get_world_pos(ntree, visited)
            scroll_x, scroll_y = canvas_scroll_offset(parent_node)
            base_x -= scroll_x
            base_y -= scroll_y
            cont_w = int(parent_node.width)
            cont_h = int(parent_node.height)
        else:
            base_x, base_y = 0, 0
            cont_w, cont_h = canvas_preview_size(ntree) if ntree else (1024, 1024)

        if active_layout_parent(self) is not None:
            return base_x, base_y
        anc = canvas_layout_anchor(self) if anchor is None else int(anchor)
        col = anc % 3
        row = anc // 3

        w = int(self.width)
        h = int(self.height)

        if col == 0:
            off_x = 0
        elif col == 1:
            off_x = int(round((cont_w - w) * 0.5))
        else:
            off_x = cont_w - w

        if row == 0:
            off_y = 0
        elif row == 1:
            off_y = int(round((cont_h - h) * 0.5))
        else:
            off_y = cont_h - h

        return base_x + off_x, base_y + off_y

    def get_world_pos(self, ntree, visited=None):
        cache = _canvas_draw_cache
        if cache is None or cache['tree'] != ntree:
            return self.calculate_world_pos(ntree, visited)
        positions = cache.setdefault('world_positions', {})
        if self in positions and (visited is None or self not in visited):
            return positions[self]
        result = self.calculate_world_pos(ntree, visited)
        if visited is None:
            positions[self] = result
        return result

    def calculate_world_pos(self, ntree, visited):
        if canvas_is_layer(self):
            return canvas_layer_frame(self)[:2]
        if self.armory_type == '3' and self.container_ui == 'WINDOW' and simulation_value(self, 'maximized', False):
            layer = canvas_entire_layout_layer(self)
            return canvas_layer_frame(layer)[:2] if layer is not None else (0, 0)
        dx, dy = simulation_value(self, 'window_offset', (0, 0))
        ancestors = {self} if visited is None else visited | {self}
        parent = get_parent_node(self)
        if parent is not None and parent not in ancestors:
            if parent.limit_child_margin:
                local = self.get_child_margin_position(ntree, parent, (self.width, self.height), dx, dy)
                px, py = parent.get_world_pos(ntree, ancestors)
                sx, sy = canvas_scroll_offset(parent)
                return px + local[0] - sx, py + local[1] - sy
            local = layout_child_position(ntree, self)
            if local is not None:
                x, y = parent.get_world_pos(ntree, ancestors)
                scroll_x, scroll_y = canvas_scroll_offset(parent)
                return x + local[0] - scroll_x + dx, y + local[1] - scroll_y + dy
        ax, ay = self.get_anchor_origin(ntree, visited)
        x, y = canvas_layout_position(self)
        return int(ax + x + dx), int(ay + y + dy)

    def get_child_margin_position(self, tree, parent, size, dx=0, dy=0, *, preview=True):
        local = layout_child_position(tree, self, preview=preview)
        if local is None:
            anchor = canvas_layout_anchor(self, preview=preview)
            x, y = canvas_layout_position(self, preview=preview)
            parent_size = (canvas_element_size(parent, 'width', preview=preview),
                           canvas_element_size(parent, 'height', preview=preview))
            local = (x + round((parent_size[0] - size[0]) * (anchor % 3) / 2),
                     y + round((parent_size[1] - size[1]) * (anchor // 3) / 2))
        return canvas_limit_child_position(self, (local[0] + dx, local[1] + dy), size, preview=preview)

    def to_armory_dict(self, elem_id, parent_id):
        t_int = int(self.armory_type)
        if t_int in CANVAS_SHAPE_TYPES:
            t_int = canvas_shape_type(t_int)
            if self.shape_fill:
                t_int = CANVAS_FILLED_SHAPES[t_int]
        data = {
            "id": elem_id,
            "type": t_int,
            "name": self.element_name,
            "event": self.event_name,
            "x": int(self.pos_x),
            "y": int(self.pos_y),
            "width": canvas_element_size(self, 'width', preview=False),
            "height": canvas_element_size(self, 'height', preview=False),
            "rotation": self.rotation,
            "_editor_rotation_unit": "radians",
            "text": canvas_title_text(self) if canvas_has_window_title(self) else canvas_element_text(self),
            "asset": canvas_runtime_asset_name(self),
            "progress_at": int(self.progress_at),
            "progress_total": int(self.progress_total),
            "strength": clean_number(self.strength),
            "alignment": int(self.alignment),
            "anchor": int(self.anchor),
            "parent": parent_id,
            "children": [],
            "visible": bool(self.visible),
        }

        if canvas_is_layer(self):
            data.update(x=0, y=0, rotation=0, anchor=0, asset="", text="", event="")
            if self.layer_scale_mode == 'ENTIRE':
                data['x'], data['y'] = canvas_layer_frame(self, preview=False)[:2]
            else:
                data['_editor_stretch'] = {'mode': 'BOTH', 'offsets': [0, 0]}
            data['_editor_features'] = export_canvas_features(self, t_int)
            return data

        responsive = canvas_responsive_document(self)
        if responsive:
            data['_editor_responsive_layout'] = responsive
        if canvas_layer_scale(self, preview=False) != 1:
            data['_editor_unscaled_geometry'] = {
                prop: self.get(prop, fallback) for prop, fallback in (
                    ('pos_x', 40), ('pos_y', 40), ('width', 150), ('height', 48),
                    ('_stretch_width', 0), ('_stretch_height', 0))}
            data['_editor_unscaled_geometry'].update(
                text_offset=self.text_offset, use_local_padding=self.use_local_padding,
                text_padding_vertical=list(self.text_padding_vertical), layout_padding=list(self.layout_padding),
                layout_margin=list(self.layout_margin), child_margin=list(self.child_margin),
                radio_spacing=self.radio_spacing)
            if t_int in TEXT_CAPABLE_TYPES or canvas_has_window_title(self):
                data['_editor_unscaled_geometry'].update(font_mode=self.font_mode, font_size=self.font_size)
        local = layout_child_position(self.id_data, self, preview=False) if parent_id is not None else None
        parent = get_parent_node(self) if parent_id is not None else None
        managed_layout = local is not None
        if parent is not None and parent.limit_child_margin:
            local = self.get_child_margin_position(self.id_data, parent, (data['width'], data['height']), preview=False)
        if local is not None:
            data["_editor_layout_manual"] = [self.pos_x, self.pos_y, int(self.anchor)]
            data["x"], data["y"] = local
            data["anchor"] = 0
        if (t_int in LAYOUT_CONTAINER_TYPES and (self.radio_layout_mode != 'NONE' or self.radio_simulate)) or self.ignore_parent_layout:
            data["_editor_layout_group"] = {
                "mode": self.radio_layout_mode if t_int in LAYOUT_CONTAINER_TYPES else "NONE",
                "spacing": canvas_layer_pixels(self, self.radio_spacing),
                "padding": [canvas_layer_pixels(self, value) for value in self.layout_padding], "alignment": self.layout_child_alignment,
                "reverse": self.layout_reverse, "radio": self.radio_simulate,
                "ignore": self.ignore_parent_layout,
                "proportional": self.layout_proportional, "use_child_scale": self.layout_use_child_scale,
                "grid_rows": self.grid_rows, "grid_columns": self.grid_columns,
                "control_size": list(self.layout_control_size), "force_expand": list(self.layout_force_expand),
            }

        if local is not None:
            data['_editor_layout_preferred_size'] = [canvas_layer_pixels(self, self.get(axis, default))
                                                    for axis, default in (('width', 150), ('height', 48))]
        if self.stretch_mode != 'NONE':
            key = '_editor_layout_stretch' if managed_layout else '_editor_stretch'
            data[key] = {
                'mode': self.stretch_mode,
                'offsets': [canvas_layer_pixels(self, self.get('_stretch_' + axis, 0)) for axis in ('width', 'height')],
            }

        if t_int in TEXT_CAPABLE_TYPES or canvas_has_window_title(self):
            if self.asset_name:
                data["font"] = self.asset_name
            data["font_mode"] = self.font_mode
            if canvas_layer_scale(self) != 1 and self.font_mode != 'HEIGHT':
                data["font_mode"] = 'FIXED'
                data["font_size"] = canvas_node_font_size(self, self.id_data)
            elif self.font_mode == 'FIXED':
                data["font_size"] = self.font_size
            if t_int == 0:
                data["multiline"] = self.multiline or self.wrap_text
                text = normalize_text_lines(canvas_element_text(self))
                data["text"] = text if self.multiline or self.wrap_text else text.replace("\n", " ")
        if t_int in TEXT_LAYOUT_TYPES or canvas_has_window_title(self):
            if t_int != 0 or self.text_vertical_align != 'MIDDLE':
                data["text_vertical_align"] = self.text_vertical_align
            if self.use_local_padding or canvas_layer_scale(self) != 1:
                data["text_offset"] = canvas_text_padding(self)

        if self.use_element_color and t_int != 3:
            argb_col = rgba_to_argb_int(self.element_color)
            data["color"] = argb_col
            if t_int == 0:
                data["color_text"] = argb_col

        if t_int in {18, 19} and self.use_progress_color:
            data["color_progress"] = rgba_to_argb_int(self.color_progress)

        if (t_int in TEXT_OVERRIDE_TYPES or canvas_has_window_title(self)) and self.use_text_override:
            data["color_text"] = rgba_to_argb_int(self.color_text)
        if t_int in TEXT_HOVER_TYPES and self.use_hover_override:
            data["color_hover"] = rgba_to_argb_int(self.color_hover)
        if t_int == 2 and self.use_press_override:
            data["color_press"] = rgba_to_argb_int(self.color_press)

        features = export_canvas_features(self, t_int)
        if t_int == 2 and self.control_variant != 'STEPPER' and self.button_theme_variant:
            features['button_theme_variant'] = self.button_theme_variant
            features['button_variant_resolved'] = []
            base_key = 'PANEL_BG_COL' if canvas_has_top_bar(self) else 'BUTTON_COL'
            for field, key in (('color', base_key), ('color_hover', 'BUTTON_HOVER_COL'),
                               ('color_press', 'BUTTON_PRESSED_COL'), ('color_text', 'BUTTON_TEXT_COL')):
                value = canvas_button_variant_value(self, key)
                if value is not None and field not in data:
                    data[field] = value
                    features['button_variant_resolved'].append(field)
        if features:
            data['_editor_features'] = features

        return data

# --- Node Subclasses ---
for _orientation in ('portrait', 'landscape'):
    _prefix = f'responsive_{_orientation}_'
    _props = ArmoryCanvasNodeBase.__annotations__
    _props[_prefix + 'enabled'] = BoolProperty(name="Enable Overrides", default=True,
        description="Apply this orientation’s overrides. Disable to use Base and keep the saved overrides",
        update=mark_tree_dirty)
    for _axis in ('width', 'height'):
        _props[_prefix + _axis] = IntProperty(name=_axis.title(), min=0, update=mark_tree_dirty)
    _props[_prefix + 'anchor'] = EnumProperty(name="Anchor",
        items=[('INHERIT', "Inherit Base", ""), *CANVAS_ANCHOR_ITEMS], update=mark_tree_dirty)
    _props[_prefix + 'stretch'] = EnumProperty(name="Stretch",
        items=[('INHERIT', "Inherit Base", "", 4), *STRETCH_ITEMS], default='INHERIT', update=mark_tree_dirty)
    _props[_prefix + 'direction'] = EnumProperty(name="Group Direction", items=[
        ('INHERIT', "Inherit Base", ""), ('NONE', "Manual", ""), ('VERTICAL', "Vertical", ""),
        ('HORIZONTAL', "Horizontal", ""), ('GRID', "Grid", ""),
    ], update=mark_tree_dirty)
    _props[_prefix + 'spacing'] = IntProperty(name="Group Spacing", description="-1 inherits Base",
        default=-1, min=-1, max=512, update=mark_tree_dirty)
    for _field, _size in _RESPONSIVE_VECTORS.items():
        _props[_prefix + _field + '_enabled'] = BoolProperty(update=mark_tree_dirty)
        _props[_prefix + _field] = IntVectorProperty(name=_field.replace('_', ' ').title(),
            size=_size, min=0 if _field == 'margin' else -2147483647, update=mark_tree_dirty)


class ArmoryCanvasEmptyNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasEmptyNode'
    bl_label = 'Group'
    default_armory_type = '3'
    node_group_category = 'BASIC'

class ArmoryCanvasTextNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasTextNode'
    bl_label = 'Text'
    default_armory_type = '0'
    node_group_category = 'BASIC'

class ArmoryCanvasImageNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasImageNode'
    bl_label = 'Image'
    default_armory_type = '1'
    node_group_category = 'BASIC'

class ArmoryCanvasButtonNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasButtonNode'
    bl_label = 'Button'
    default_armory_type = '2'
    node_group_category = 'BUTTONS'

class ArmoryCanvasCheckNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasCheckNode'
    bl_label = 'Check'
    default_armory_type = '6'
    node_group_category = 'BUTTONS'

    def init(self, context):
        super().init(context)
        self.preview_checked = False

class ArmoryCanvasRadioNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasRadioNode'
    bl_label = 'Radio'
    default_armory_type = '7'
    node_group_category = 'BUTTONS'

    def init(self, context):
        super().init(context)
        self.radio_style = 'DOT'
        self.preview_radio_selected = False

class ArmoryCanvasTextInputNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasTextInputNode'
    bl_label = 'Text Input'
    default_armory_type = '10'
    node_group_category = 'INPUTS'

class ArmoryCanvasTextAreaNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasTextAreaNode'
    bl_label = 'Text Area'
    default_armory_type = '20'
    node_group_category = 'INPUTS'

class ArmoryCanvasKeyInputNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasKeyInputNode'
    bl_label = 'Key Capture'
    default_armory_type = '11'
    node_group_category = 'INPUTS'

class ArmoryCanvasComboBoxNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasComboBoxNode'
    bl_label = 'Combo Box'
    default_armory_type = '8'
    node_group_category = 'INPUTS'

class ArmoryCanvasSliderNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasSliderNode'
    bl_label = 'Slider'
    default_armory_type = '9'
    node_group_category = 'INPUTS'

class ArmoryCanvasRectNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasRectNode'
    bl_label = 'Rect'
    default_armory_type = '13'
    node_group_category = 'SHAPES'

class ArmoryCanvasFilledRectNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasFilledRectNode'
    bl_label = 'Rect'
    default_armory_type = '12'
    node_group_category = 'SHAPES'

class ArmoryCanvasCircleNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasCircleNode'
    bl_label = 'Circle'
    default_armory_type = '15'
    node_group_category = 'SHAPES'

class ArmoryCanvasFilledCircleNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasFilledCircleNode'
    bl_label = 'Circle'
    default_armory_type = '14'
    node_group_category = 'SHAPES'

class ArmoryCanvasTriangleNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasTriangleNode'
    bl_label = 'Triangle'
    default_armory_type = '17'
    node_group_category = 'SHAPES'

class ArmoryCanvasFilledTriangleNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasFilledTriangleNode'
    bl_label = 'Triangle'
    default_armory_type = '16'
    node_group_category = 'SHAPES'

CANVAS_ELEMENT_COLOR_LABELS = {
    'element_color': 'Base', 'color_text': 'Text', 'color_hover': 'Hover', 'color_press': 'Pressed',
    'line_color': 'Line', 'shadow_color': 'Shadow', 'end_color': 'End Button',
    'text_background_color': 'Background', 'tooltip_text_color': 'Tooltip Text',
    'top_bar_base': 'Top Bar', 'modal_backdrop_color': 'Backdrop', 'slider_thumb_color': 'Thumb',
    'empty_outline_color': 'Dash', 'combo_select_color': 'Selected Option',
    'progress_covered_text_color': 'Text Over Fill', 'color_progress': 'Progress',
    'scroll_bar_color': 'Thumb', 'scroll_track_color': 'Track',
}


CANVAS_GRADIENT_TYPES = (
    ('LINEAR', "Linear", "Blend along an axis"),
    ('REFLECT', "Reflected", "Mirror the blend in both directions from the center"),
    ('RADIAL', "Radial / Sphere", "Blend outward from a center point"),
    ('DIAMOND', "Diamond", "Blend outward along diamond-shaped contours"),
    ('ANGULAR', "Angular", "Blend through one turn around a center point"),
    ('SQUARE', "Square", "Blend outward along square contours"),
)
_CANVAS_GRADIENT_TYPE_IDS = tuple(item[0] for item in CANVAS_GRADIENT_TYPES)


_CANVAS_VIEW_COLOR_LABELS = {"canvas_bg_color": "Area", "canvas_border_color": "Border"}


def canvas_paint_property_suffixes():
    return ('_paint', '_end', '_angle', '_gradient_type', '_origin', '_distance',
            '_gradient_scale', '_interpolation', '_stop_count',
            *(name for index in range(_CANVAS_GRADIENT_EXTRA_STOPS)
              for name in canvas_gradient_stop_properties("", index)))


def add_canvas_paint_properties(owner, prop):
    owner.__annotations__[prop + '_paint'] = EnumProperty(
        items=[('SOLID', "Solid", "Use one color"), ('GRAD', "Grad", "Blend between two colors")],
        default='SOLID', update=mark_tree_dirty,
    )
    owner.__annotations__[prop + '_end'] = FloatVectorProperty(
        name="End", subtype='COLOR', size=4, min=0, max=1, default=(1, 1, 1, 1), update=mark_tree_dirty,
    )
    owner.__annotations__[prop + '_angle'] = FloatProperty(
        name="Direction", subtype='ANGLE', default=0, update=mark_tree_dirty,
    )
    owner.__annotations__[prop + '_gradient_type'] = EnumProperty(
        name="Type", items=CANVAS_GRADIENT_TYPES, default='LINEAR', update=mark_tree_dirty,
    )
    owner.__annotations__[prop + '_origin'] = FloatVectorProperty(
        name="Center", size=2, default=(.5, .5), update=mark_tree_dirty,
    )
    owner.__annotations__[prop + '_distance'] = FloatProperty(
        name="Distance", description="Gradient length relative to element dimensions; zero fits the default",
        min=0, default=0, update=mark_tree_dirty,
    )
    owner.__annotations__[prop + '_gradient_scale'] = FloatProperty(
        name="Scale", subtype='FACTOR', min=.01, soft_max=4, default=1, update=mark_tree_dirty,
    )
    owner.__annotations__[prop + '_interpolation'] = EnumProperty(
        name="Interpolation", items=[(key, label, "") for key, label in zip(
            _CANVAS_GRADIENT_INTERPOLATIONS, ("Linear", "Constant", "Smooth", "B-Spline"))],
        default='LINEAR', update=mark_tree_dirty,
    )
    owner.__annotations__[prop + '_stop_count'] = IntProperty(
        min=0, max=_CANVAS_GRADIENT_EXTRA_STOPS, default=0, update=mark_tree_dirty,
    )
    for index in range(_CANVAS_GRADIENT_EXTRA_STOPS):
        position, color = canvas_gradient_stop_properties(prop, index)
        owner.__annotations__[position] = FloatProperty(
            name="Position", subtype='FACTOR', min=.001, max=.999, default=.5, update=mark_tree_dirty,
        )
        owner.__annotations__[color] = FloatVectorProperty(
            name="Color", subtype='COLOR', size=4, min=0, max=1, default=(.5,.5,.5,1), update=mark_tree_dirty,
        )


for _color_prop in CANVAS_ELEMENT_COLOR_LABELS:
    add_canvas_paint_properties(ArmoryCanvasNodeBase, _color_prop)


class ArmoryCanvasProgressNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasProgressNode'
    bl_label = 'Progress Bar'
    default_armory_type = '18'
    node_group_category = 'PROGRESS'

    def init(self, context):
        super().init(context)
        self.width = 200
        self.height = 32
        self.progress_at = 75
        self.alignment = '2'
        self.progress_total = 100

class ArmoryCanvasCProgressNode(ArmoryCanvasNodeBase):
    bl_idname = 'ArmoryCanvasCProgressNode'
    bl_label = 'Circular Progress'
    default_armory_type = '19'
    node_group_category = 'PROGRESS'

    def init(self, context):
        super().init(context)
        self.width = 120
        self.height = 120
        self.strength = 8.0
        self.progress_at = 65
        self.alignment = '1'
        self.progress_total = 100

# -------------------------------------------------------------------------
# 3. Coordinate & Shape Geometry Helpers
# -------------------------------------------------------------------------
def transform_point(lx, ly, center, cos_a, sin_a):
    return (
        lx * cos_a - ly * sin_a + center.x,
        lx * sin_a + ly * cos_a + center.y,
    )

def get_element_corners_view(node, ntree):
    cache = _canvas_draw_cache
    if cache is not None and cache['tree'] == ntree:
        corners = cache['corners']
        if node not in corners:
            corners[node] = calculate_element_corners(node, ntree)
        return corners[node]
    return calculate_element_corners(node, ntree)


def canvas_element_pose(node, tree):
    cache = _canvas_draw_cache
    poses = cache.setdefault('poses', {}) if cache is not None and cache['tree'] == tree else {}
    if node in poses:
        return poses[node]
    top = canvas_view_top(tree)

    def center_of(element):
        x, y = element.get_world_pos(tree)
        return x + element.width / 2, top - y - element.height / 2

    def pivot_of(element, center):
        x, y = element.pivot
        return Vector((center[0] + (x - .5) * element.width,
                       center[1] + (y - .5) * element.height))

    def rotate(point, pivot, angle):
        return transform_point(point[0] - pivot.x, point[1] - pivot.y, pivot,
                               math.cos(angle), math.sin(angle))

    center = center_of(node)
    angle = 0 if canvas_is_layer(node) else -canvas_transform_rotation(node)
    if angle:
        center = rotate(center, pivot_of(node, center), angle)
    visited = {node}
    parent = get_parent_node(node)
    while parent is not None and parent not in visited:
        visited.add(parent)
        rotation = -canvas_transform_rotation(parent)
        if rotation and not canvas_is_layer(parent):
            center = rotate(center, pivot_of(parent, center_of(parent)), rotation)
            angle += rotation
        parent = get_parent_node(parent)
    poses[node] = Vector(center), angle
    return poses[node]


def canvas_anchor_gizmo_points(node, tree, corners):
    """Return the corresponding points on the target and the selected element."""
    if canvas_is_layer(node) or active_layout_parent(node) is not None:
        return None
    anchor = canvas_layout_anchor(node)
    u, v = (anchor % 3) / 2, (anchor // 3) / 2
    parent = get_parent_node(node)
    if parent is None:
        width, height = canvas_preview_size(tree)
        target = (u * width, canvas_view_top(tree) - v * height)
    else:
        frame = get_element_corners_view(parent, tree)[0]
        target = tuple(frame[3][axis] + u * (frame[2][axis] - frame[3][axis])
                       + v * (frame[0][axis] - frame[3][axis]) for axis in range(2))
    point = tuple(corners[3][axis] + u * (corners[2][axis] - corners[3][axis])
                  + v * (corners[0][axis] - corners[3][axis]) for axis in range(2))
    return target, point


def canvas_pivot_view(node, tree):
    center, angle = canvas_element_pose(node, tree)
    return transform_point((node.pivot[0] - .5) * node.width,
                           (node.pivot[1] - .5) * node.height,
                           center, math.cos(angle), math.sin(angle))


def calculate_element_corners(node, ntree):
    w, h = float(node.width), float(node.height)
    center, angle = canvas_element_pose(node, ntree)
    cos_a, sin_a = math.cos(angle), math.sin(angle)

    local_corners = [
        (-w * 0.5, -h * 0.5),
        ( w * 0.5, -h * 0.5),
        ( w * 0.5,  h * 0.5),
        (-w * 0.5,  h * 0.5),
    ]
    world_corners = [transform_point(lx, ly, center, cos_a, sin_a) for lx, ly in local_corners]
    rot_handle = transform_point(0.0, h * 0.5 + 32.0, center, cos_a, sin_a)
    return world_corners, (center.x, center.y), rot_handle

def get_shape_points_view(node, ntree):
    w, h = float(node.width), float(node.height)
    center, angle = canvas_element_pose(node, ntree)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    t_int = int(node.armory_type)

    if t_int in {14, 15, 19}:
        segs = 64
        pts = []
        for i in range(segs):
            theta = (2.0 * math.pi * i) / segs
            lx = math.cos(theta) * (w * 0.5)
            ly = math.sin(theta) * (h * 0.5)
            pts.append(transform_point(lx, ly, center, cos_a, sin_a))
        return pts, (t_int == 14)

    elif t_int in {16, 17}:
        local_tri = [
            (-w * 0.5, -h * 0.5),
            ( w * 0.5, -h * 0.5),
            ( 0.0,      h * 0.5),
        ]
        pts = [transform_point(lx, ly, center, cos_a, sin_a) for lx, ly in local_tri]
        return pts, (t_int == 16)

    else:
        local_rect = [
            (-w * 0.5, -h * 0.5),
            ( w * 0.5, -h * 0.5),
            ( w * 0.5,  h * 0.5),
            (-w * 0.5,  h * 0.5),
        ]
        pts = [transform_point(lx, ly, center, cos_a, sin_a) for lx, ly in local_rect]
        filled = t_int not in {0, 3, 13, 19}
        return pts, filled

def point_in_quad(pt, quad):
    x, y = pt
    inside = False
    n = len(quad)
    p1x, p1y = quad[0]
    for i in range(1, n + 1):
        p2x, p2y = quad[i % n]
        if min(p1y, p2y) < y <= max(p1y, p2y) and x <= max(p1x, p2x):
            if p1y != p2y:
                xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if p1x == p2x or x <= xinters:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside

# -------------------------------------------------------------------------
# 4. Pixel-Perfect GPU Visual Canvas Renderer
# -------------------------------------------------------------------------
def snap_px(pt):
    return (round(pt[0]), round(pt[1]))

def snap_px_half(pt):
    return (math.floor(pt[0]) + 0.5, math.floor(pt[1]) + 0.5)

def draw_canvas_element_line(shader, node, points, zoom, required=False, *, exclude=None, placement=None):
    if required or node.line_enabled:
        shader.bind()
        draw_thick_closed_loop(shader, points, node.line_thickness * zoom * canvas_entire_style_scale(node),
                               display_rgba(canvas_preview_ink(node, canvas_paint_color(node, "line_color"))),
                               placement or node.line_position, exclude=exclude)


def canvas_shadow_position(node, x, y, zoom):
    dx, dy = node.shadow_offset
    zoom *= canvas_entire_style_scale(node)
    return x + dx * zoom, y - dy * zoom


def draw_canvas_surface_shadow(shader, node, points, zoom, stroke=None):
    if node.shadow_enabled and canvas_draw_enabled("view_shadows"):
        shifted = [canvas_shadow_position(node, *point, zoom) for point in points]
        if stroke is None:
            draw_reference_fill(shader, shifted, canvas_preview_ink(node, canvas_paint_color(node, "shadow_color")))
        else:
            shader.bind()
            draw_thick_closed_loop(shader, shifted, stroke * zoom * canvas_entire_style_scale(node),
                                   display_rgba(canvas_preview_ink(node, canvas_paint_color(node, "shadow_color"))), node.line_position)


def draw_canvas_label(node, font, label, x, y, zoom, color, *, outside=False,
                      text_run=(), text_width=None, angle=0, rotate=True):
    if not canvas_draw_enabled("view_text"):
        return
    if rotate:
        angle -= node.text_rotation
    def draw_at(px, py, ink):
        gradient = isinstance(ink, CanvasGradient)
        if not text_run and not gradient:
            blf.color(font, *ink)
            blf.position(font, px, py, 0)
            blf.draw(font, label)
            return
        run = text_run or tuple((char, blf.dimensions(font, label[:index])[0])
                                for index, char in enumerate(label))
        width = max(1, blf.dimensions(font, label)[0] if text_width is None else text_width)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        if not gradient:
            blf.color(font, *ink)
        samples = canvas_gradient_samples(ink) if gradient else None
        for character, offset in run:
            if gradient:
                uv = (canvas_gradient_uv((px + offset * cos_a, py + offset * sin_a))
                      if _canvas_gradient_basis is not None else (offset / width, .5))
                blf.color(font, *canvas_gradient_mix(ink, canvas_gradient_factor(ink, uv), samples))
            blf.position(font, px + offset * cos_a, py + offset * sin_a, 0)
            blf.draw(font, character)

    if angle:
        blf.rotation(font, angle)
        blf.enable(font, blf.ROTATION)
    try:
        if outside and node.outside_text_shadow and canvas_draw_enabled("view_shadows"):
            draw_at(*canvas_shadow_position(node, x, y, zoom),
                    display_rgba(canvas_preview_ink(node, canvas_paint_color(node, "shadow_color"))))
        draw_at(x, y, display_rgba(canvas_preview_ink(node, color, text=True)))
    finally:
        if angle:
            blf.disable(font, blf.ROTATION)


def draw_thick_closed_loop(shader, pts_r, thickness_px, color, placement=None, *, exclude=None):
    verts = []
    for point in pts_r:
        vertex = Vector(point)
        if not verts or (vertex - verts[-1]).length > 1e-5:
            verts.append(vertex)
    if len(verts) > 1 and (verts[0] - verts[-1]).length <= 1e-5:
        verts.pop()
    n = len(verts)
    if n < 3:
        return
    thickness = float(thickness_px) if placement else max(1, float(thickness_px))
    legacy = placement is None
    placement = placement or "CENTER"
    outward = thickness if placement == "OUTSIDE" else thickness * 0.5 if placement == "CENTER" else 0.0
    inward = thickness - outward
    if inward and not legacy:
        inward = min(inward, min(max(p[i] for p in pts_r) - min(p[i] for p in pts_r)
                                 for i in range(2)) * 0.24)

    area2 = 0.0
    for i in range(n):
        j = (i + 1) % n
        area2 += verts[i].x * verts[j].y - verts[j].x * verts[i].y
    ccw = 1.0 if area2 >= 0.0 else -1.0

    outer_pts = []
    inner_pts = []
    for i in range(n):
        p_prev = verts[(i - 1) % n]
        p_curr = verts[i]
        p_next = verts[(i + 1) % n]

        e1 = (p_curr - p_prev)
        e2 = (p_next - p_curr)
        if e1.length < 1e-5 or e2.length < 1e-5:
            outer_pts.append((p_curr.x, p_curr.y))
            inner_pts.append((p_curr.x, p_curr.y))
            continue

        e1.normalize()
        e2.normalize()
        n1 = Vector((e1.y * ccw, -e1.x * ccw))
        n2 = Vector((e2.y * ccw, -e2.x * ccw))
        miter = n1 + n2
        if miter.length < 1e-4:
            miter = n1
        else:
            miter.normalize()
            dot = max(0.25, miter.dot(n1))
            miter *= (1.0 / min(dot, 2.5))

        o_p = p_curr + miter * outward
        i_p = p_curr - miter * inward
        outer_pts.append((o_p.x, o_p.y))
        inner_pts.append((i_p.x, i_p.y))

    tris = []
    for i in range(n):
        j = (i + 1) % n
        o0, o1 = outer_pts[i], outer_pts[j]
        i0, i1 = inner_pts[i], inner_pts[j]
        tris.extend([o0, o1, i1, o0, i1, i0])

    if exclude:
        tris = canvas_exclude_convex_area(tris, exclude)
    if not tris:
        return
    canvas_draw_paint(shader, 'TRIS', tris, color)

def canvas_exclude_convex_area(triangles, boundary):
    """Keep only stroke triangles outside a counterclockwise boundary."""
    edges = [(a, (b[0] - a[0], b[1] - a[1]))
             for a, b in zip(boundary, boundary[1:] + boundary[:1])]
    result = []
    for index in range(0, len(triangles), 3):
        polygon = triangles[index:index + 3]
        for (x, y), (dx, dy) in edges:
            if not polygon:
                break
            inside, outside = [], []
            previous = polygon[-1]
            prior = dx * (previous[1] - y) - dy * (previous[0] - x)
            for point in polygon:
                side = dx * (point[1] - y) - dy * (point[0] - x)
                if (side >= 0) != (prior >= 0):
                    t = prior / (prior - side)
                    crossing = tuple(a + (b - a) * t for a, b in zip(previous, point))
                    inside.append(crossing)
                    outside.append(crossing)
                (inside if side >= 0 else outside).append(point)
                previous, prior = point, side
            for i in range(1, len(outside) - 1):
                result.extend((outside[0], outside[i], outside[i + 1]))
            polygon = inside
    return result


def draw_square_handle(shader, center_r, half_size, fill_col, border_col):
    cx, cy = round(center_r[0]), round(center_r[1])
    hs = round(half_size)
    pts = [
        (cx - hs, cy - hs),
        (cx + hs, cy - hs),
        (cx + hs, cy + hs),
        (cx - hs, cy + hs),
    ]
    batch_f = batch_for_shader(shader, 'TRI_FAN', {"pos": pts})
    shader.uniform_float("color", fill_col)
    batch_f.draw(shader)

    loop_pts = [snap_px_half(p) for p in pts]
    batch_b = batch_for_shader(shader, 'LINE_STRIP', {"pos": loop_pts + [loop_pts[0]]})
    shader.uniform_float("color", border_col)
    gpu.state.line_width_set(1.0)
    batch_b.draw(shader)

def reference_surface(node, kind):
    return canvas_element_color(node, kind)


def reference_text_color(node, kind):
    return canvas_control_text_color(node, kind)


def draw_reference_fill(shader, points, color):
    canvas_draw_paint(shader, 'TRI_FAN', points, display_rgba(color))


class CanvasWidgetGeometry:
    def __init__(self, corners):
        self.origin = Vector(corners[0])
        horizontal = Vector(corners[1]) - self.origin
        vertical = Vector(corners[3]) - self.origin
        self.width, self.height = horizontal.length, vertical.length
        self.ux, self.uy = horizontal.normalized(), vertical.normalized()

    def point(self, x, y):
        return tuple(self.origin + self.ux * x + self.uy * y)

    def box(self, x0, y0, x1, y1, radius=0):
        points = [self.point(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
        return canvas_rounded_points(points, radius) if radius else points

    def circle(self, x, y, radius):
        return [self.point(x + radius * math.cos(i * math.tau / 32),
                           y + radius * math.sin(i * math.tau / 32)) for i in range(32)]


def draw_reference_empty(shader, corners, zoom, color):
    dash = max(3, 8 * zoom)
    lines = []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        start, end = Vector(a), Vector(b)
        direction = end - start
        length = direction.length
        if length < 1:
            continue
        direction /= length
        # Scale on-screen dashes for very large, zoomed-in empty elements.
        step = max(dash, length / 512)
        for i in range(math.ceil(length / step)):
            offset = i * step
            lines.extend((tuple(start + offset * direction),
                          tuple(start + min(length, offset + step * .62) * direction)))
    if lines:
        canvas_draw_paint(shader, 'LINES', lines, display_rgba(color))


def draw_reference_image(shader, corners, zoom, color, surface):
    box = CanvasWidgetGeometry(corners)
    w, h = box.width, box.height
    draw_reference_fill(shader, box.box(0, 0, w, h, 5 * zoom), color)
    # Two overlapping peaks make a recognizable placeholder at any aspect ratio.
    for left, peak, peak_height, right in ((.03, .32, .64, .79), (.26, .68, .48, .97)):
        points = [box.point(w * x, h * y) for x, y in
                  ((left, .06), (right, .06), (peak, peak_height))]
        draw_reference_fill(shader, points, surface)
    draw_reference_fill(shader, box.circle(w * .77, h * .74, min(w, h) * .10), surface)


def draw_canvas_shape_surface(shader, node, points, zoom, *, fill=None, outline=False, required=False):
    if fill is not None:
        draw_canvas_surface_shadow(shader, node, points, zoom)
        draw_reference_fill(shader, points, fill)
    elif outline:
        draw_canvas_surface_shadow(shader, node, points, zoom, node.line_thickness)
    if outline:
        draw_canvas_element_line(shader, node, points, zoom, required=required)


def draw_reference_progress(shader, node, kind, corners, zoom, surface, *, slider_ratio=None, slider_ink=None):
    box = CanvasWidgetGeometry(corners)
    w, h = box.width, box.height
    if w < 2 or h < 2:
        return
    slider = slider_ratio is not None
    if slider:
        ratio, color = slider_ratio, slider_ink
        number = canvas_slider_number(node, ratio)
    else:
        number = (simulation_value(node, "progress", node.progress_at)
                  if kind == 19 and node.interactible else node.progress_at)
        ratio = max(0, min(1, number / max(1, node.progress_total)))
        color = (canvas_paint_color(node, "color_progress") if node.use_progress_color
                 else canvas_theme_color(node.id_data, 'ACCENT_COL'))
    prefix = "slider" if slider else "progress"
    caption_outside = getattr(node, prefix + "_text_outside")
    value_outside = getattr(node, prefix + "_value_outside")
    percentage = f'{ratio:.0%}' if getattr(node, prefix + "_show_percentage") else ''
    value = f'{number:g}' if getattr(node, prefix + "_show_value") else ''
    readout = "  ".join(part for part in (percentage, value) if part)
    caption = node.text_content
    label = "  ".join(part for part in ("" if caption_outside else caption,
                                        "" if value_outside else readout) if part)
    font = get_blf_font_id(node)
    font_px = max(1, round(canvas_node_font_size(node, node.id_data) * zoom))
    blf.size(font, font_px)
    tw, th = canvas_text_dimensions(font, font_px, label)
    padding = canvas_text_padding(node) * zoom
    align = int(node.alignment)
    label_x = (padding, (w - tw) / 2, w - tw - padding)[align]
    text_color = reference_text_color(node, kind)
    if kind == 18 or slider:
        radius = canvas_preview_radius(node, zoom)
        outline = canvas_rounded_points([(0, 0), (w, 0), (w, h), (0, h)], radius)
        surface_points = [box.point(*point) for point in outline]
        draw_canvas_shape_surface(shader, node, surface_points, zoom,
                                  fill=canvas_preview_ink(node, surface))
        if ratio:
            fill_x = ratio * w
            clipped = []
            previous = outline[-1]
            for point in outline:
                if (previous[0] <= fill_x) != (point[0] <= fill_x):
                    fraction = (fill_x - previous[0]) / (point[0] - previous[0])
                    clipped.append((fill_x, previous[1] + fraction * (point[1] - previous[1])))
                if point[0] <= fill_x:
                    clipped.append(point)
                previous = point
            draw_reference_fill(shader, [box.point(*point) for point in clipped], canvas_preview_ink(node, color))
            mode = node.progress_fill_text_mode
            if fill_x > label_x and mode != 'OFF':
                text_color = (canvas_paint_color(node, "progress_covered_text_color") if mode == 'CUSTOM'
                              else canvas_theme_color(node.id_data, 'BUTTON_TEXT_COL'))
    else:
        rx, ry = w / 2, h / 2
        stroke = min(max(1, node.strength * zoom * canvas_entire_style_scale(node)), min(rx, ry) * .8)
        def ring(fraction, ink, shadow=False):
            segments = max(2, math.ceil(72 * fraction))
            vertices = []
            for i in range(segments + 1):
                angle = math.pi / 2 - math.tau * fraction * i / segments
                c, s = math.cos(angle), math.sin(angle)
                vertices.append((box.point(rx + rx * c, ry + ry * s),
                                 box.point(rx + (rx - stroke) * c, ry + (ry - stroke) * s)))
            tris = []
            for (outer_a, inner_a), (outer_b, inner_b) in zip(vertices, vertices[1:]):
                tris.extend((outer_a, outer_b, inner_b, outer_a, inner_b, inner_a))
            if shadow:
                tris = [canvas_shadow_position(node, *point, zoom) for point in tris]
            canvas_draw_paint(shader, 'TRIS', tris, display_rgba(ink))
        if node.shadow_enabled and canvas_draw_enabled("view_shadows"):
            ring(1, canvas_paint_color(node, "shadow_color"), shadow=True)
        ring(1, surface)
        if ratio:
            ring(ratio, color)
    top, bottom = (component * zoom for component in (canvas_layer_pixels(node, value) for value in node.text_padding_vertical))
    free = h - th - top - bottom
    y = bottom + free * {'TOP': 1, 'MIDDLE': .5, 'BOTTOM': 0}[node.text_vertical_align]
    angle = math.atan2(box.ux.y, box.ux.x)
    if label:
        draw_canvas_label(node, font, label, *box.point(label_x, y), zoom, text_color, angle=angle)
    for outside_label, baseline in ((caption if caption_outside else "", h + font_px * .3),
                                    (readout if value_outside else "", -font_px)):
        if outside_label:
            width, _ = canvas_text_dimensions(font, font_px, outside_label)
            x = (padding, (w - width) / 2, w - width - padding)[align]
            draw_canvas_label(node, font, outside_label, *box.point(x, baseline), zoom,
                              reference_text_color(node, kind), outside=True, angle=angle)


def draw_zui_reference_control(shader, node, t_int, corners, zoom):
    geometry = CanvasWidgetGeometry(corners)
    width, height = geometry.width, geometry.height
    if width < 1 or height < 1:
        return
    pt, quad = geometry.point, geometry.box

    def fill(points, color):
        draw_reference_fill(shader, points, canvas_preview_ink(node, color))

    def outline(points, color, thick=1.0):
        draw_thick_closed_loop(shader, points, max(1.0, thick * zoom), display_rgba(canvas_preview_ink(node, color)))

    def line(points, color):
        canvas_draw_paint(shader, 'LINE_STRIP', points, display_rgba(canvas_preview_ink(node, color)))

    tree = node.id_data
    text_col = reference_text_color(node, t_int)
    palette = canvas_theme_palette(node.id_data)
    state = canvas_interactive_state(node)
    bg_col = canvas_interactive_color(node, 'normal')
    hover_col = canvas_interactive_color(node, 'hover')
    font = get_blf_font_id(node)
    font_px = max(1, round(canvas_node_font_size(node, tree) * zoom))
    blf.size(font, font_px)
    def label(value, x, center_y, align='left', color=None, *, outside=False):
        value = str(value)
        tw, th = canvas_text_dimensions(font, font_px, value)
        if align == 'right':
            x -= tw
        elif align == 'center':
            x -= tw * 0.5
        x0, y0 = pt(x, center_y - th * 0.45)
        draw_canvas_label(node, font, value, round(x0), round(y0), zoom, color or text_col,
                          outside=outside, angle=math.atan2(geometry.ux.y, geometry.ux.x))
    def slider_caption(top):
        if node.text_content:
            padding = canvas_text_padding(node) * zoom
            align = int(node.alignment)
            x = (padding, width / 2, width - padding)[align]
            label(node.text_content, x, top + font_px * .7, ('left', 'center', 'right')[align], outside=True)

    pad = max(5.0, 12.0*zoom)
    if t_int == 9:
        ratio = simulation_value(node, "slider", node.preview_slider_value) if node.interactible else node.preview_slider_value
        number = canvas_slider_number(node, ratio)
        ratio = canvas_slider_fraction(node, number)
        ink = (hover_col if node.use_hover_override else palette[
            {'normal': 'slider', 'hover': 'slider_hover', 'pressed': 'slider_drag'}[state]])
        if node.slider_style == 'BAR':
            if not node.interactible:
                ink = canvas_paint_color(node, "color_progress") if node.use_progress_color else palette['slider']
            elif node.use_progress_color and state == 'normal':
                ink = canvas_paint_color(node, "color_progress")
            draw_reference_progress(shader, node, 9, corners, zoom, bg_col,
                                    slider_ratio=ratio, slider_ink=ink)
            bounds = quad(0, 0, width, height, canvas_preview_radius(node, zoom))
            draw_canvas_element_line(shader, node, bounds, zoom)
            return
        radius = min(height * .35, width * .5, 11 * zoom)
        track = min(radius * .9, 10 * zoom)
        mid = height / 2
        thumb_x = radius + (width - 2 * radius) * ratio
        track_points = quad(0, mid - track / 2, width, mid + track / 2, track / 2)
        thumb_points = geometry.circle(thumb_x, mid, radius)
        draw_canvas_surface_shadow(shader, node, track_points, zoom)
        draw_canvas_surface_shadow(shader, node, thumb_points, zoom)
        fill(track_points, bg_col)
        if ratio > 0:
            fill(quad(0, mid - track / 2, thumb_x, mid + track / 2, track / 2), ink)
        winding = geometry.ux.x * geometry.uy.y - geometry.ux.y * geometry.uy.x
        boundary = thumb_points if winding >= 0 else thumb_points[::-1]
        draw_canvas_element_line(shader, node, track_points, zoom, exclude=boundary)
        thumb_color = (canvas_paint_color(node, "slider_thumb_color") if node.use_slider_thumb_color else
                       palette['white'] if state == 'normal' else ink)
        fill(thumb_points, thumb_color)
        draw_canvas_element_line(shader, node, thumb_points, zoom, placement='OUTSIDE')
        slider_caption(mid + radius)
        if node.slider_show_value:
            label(f'{number:g}', width / 2, mid - radius - font_px * .65, 'center')
    elif t_int == 8:
        opened = simulation_value(node, "open", node.preview_combo_open) and not node.disabled
        bounds = quad(0, 0, width, height, canvas_preview_radius(node, zoom, 3))
        draw_canvas_surface_shadow(shader, node, bounds, zoom)
        fill(bounds, canvas_interactive_color(node, 'normal') if opened or node.use_element_color else palette['field'])
        draw_canvas_element_line(shader, node, bounds, zoom)
        outline(bounds, hover_col if opened or state != 'normal' else palette['normal'], 2)
        title, options = canvas_combo_content(node)
        selected = max(0, min(int(simulation_value(node,"index",node.preview_combo_index)), len(options)-1)) if options else 0
        label(title or options[selected], pad, height*0.5)
        cx, cy = width - max(13.0*zoom, height*0.35), height*0.5
        arrow = [pt(cx-5*zoom, cy+2*zoom), pt(cx+5*zoom, cy+2*zoom), pt(cx,cy-3*zoom)]
        fill(arrow, text_col)
        if opened:
            selected_color = (canvas_paint_color(node, "combo_select_color") if node.use_combo_select_override
                              else canvas_theme_color(node.id_data, 'ACCENT_SELECT_COL'))
            for i, option in enumerate(options[:24]):
                ytop = -i*height
                ybottom = -(i+1)*height
                rect = quad(0,ybottom,width,ytop)
                hovered = simulation_value(node, 'combo_hover', -1)
                color = selected_color if i == selected else hover_col if i == hovered else bg_col
                fill(rect, color)
                label(option, pad, (ytop+ybottom)*0.5)
    elif t_int in {6, 7}:
        side = min(height*0.66, width, 30*zoom)
        y0 = (height-side)*0.5
        dot = t_int == 7 and node.radio_style == 'DOT'
        selected = simulation_value(node, "radio", node.preview_radio_selected) if t_int == 7 else simulation_value(node, "checked", node.preview_checked)
        if dot:
            bounds = geometry.circle(side / 2, height / 2, side / 2)
        elif t_int == 7:
            bounds = quad(0, 0, width, height, canvas_preview_radius(node, zoom, 3))
        else:
            bounds = quad(0, y0, side, y0 + side, canvas_preview_radius(node, zoom))
        background = palette['field'] if t_int == 6 and not node.use_element_color else bg_col
        draw_canvas_surface_shadow(shader, node, bounds, zoom)
        highlighted = state in {'hover', 'pressed'} or (t_int == 7 and selected)
        fill_state = t_int == 7 and not dot and node.radio_rect_state_style == 'FILL'
        fill(bounds, hover_col if fill_state and highlighted else background)
        accent = hover_col
        highlighted = highlighted and not fill_state
        base_line = canvas_paint_color(node, "line_color") if node.line_enabled else palette['outline']
        stroke = accent if highlighted else base_line
        if node.line_enabled:
            draw_thick_closed_loop(shader, bounds, node.line_thickness * zoom * canvas_entire_style_scale(node),
                                   display_rgba(canvas_preview_ink(node, stroke)), node.line_position)
        elif t_int == 6 or dot or highlighted:
            outline(bounds, stroke, 2)
        if dot and selected:
            fill(geometry.circle(side / 2, height / 2, side * .27), accent)
        if t_int == 6 and (selected or state == 'pressed'):
            inset = side * .25
            mark_color = text_col
            line([pt(inset,y0+inset), pt(side-inset,y0+side-inset)], mark_color)
            line([pt(inset,y0+side-inset), pt(side-inset,y0+inset)], mark_color)
        text = canvas_preview_label(node)
        text_width, text_height = canvas_text_dimensions(font, font_px, text)
        padding = canvas_text_padding(node) * zoom
        left = padding if t_int == 7 and not dot else side + padding
        right = max(left, width - padding)
        align = int(node.alignment)
        x = left if align == 0 else max(left, right - text_width)
        if align == 1:
            x = max(left, (left + right - text_width) * 0.5)
        top, bottom = (canvas_layer_pixels(node, value) * zoom for value in node.text_padding_vertical)
        free = max(0, height - top - bottom - text_height)
        baseline = bottom + free * {'TOP': 1, 'MIDDLE': .5, 'BOTTOM': 0}[node.text_vertical_align]
        label(text, x, baseline + text_height * 0.45, outside=t_int == 6 or dot)

def canvas_group_badges(tree, view2d, draw_order):
    for node in draw_order:
        if not node.select or locked_group_for(node) or not node.is_effectively_visible():
            continue
        corners, _center, _rotate = get_element_corners_view(node, tree)
        x, y = view2d.view_to_region(*corners[2], clip=False)
        yield node, (x + 13, y + 6)


def draw_group_lock_badge(shader, center, locked, parent_locked=False):
    x, y = center
    border = (0.1, 0.12, 0.15, 1.0)
    body = (1.0, 0.65, 0.2, 1.0) if locked else (0.8, 0.84, 0.9, 1.0)
    if parent_locked:
        body = (1.0, 0.16, 0.16, 1.0)
    draw_square_handle(shader, center, 8, (0.23, 0.26, 0.32, 0.95), border)
    shackle = [(x - 3, y), (x - 3, y + 4), (x - 1, y + 6),
               (x + 1, y + 6), (x + 3, y + 4), (x + 3, y if locked else y + 2)]
    shader.uniform_float("color", body)
    batch_for_shader(shader, 'LINE_STRIP', {"pos": shackle}).draw(shader)
    draw_square_handle(shader, (x, y - 3), 3.5, body, border)


_canvas_image_shader = None


def canvas_image_shader():
    global _canvas_image_shader
    if _canvas_image_shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("armory_canvas_image")
        interface.smooth('VEC2', "uv")
        interface.smooth('VEC2', "localPosition")
        interface.smooth('VEC2', "paintUV")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', "transform")
        info.push_constant('VEC4', "tint")
        canvas_add_gradient_uniforms(info, 1)
        info.push_constant('VEC2', "halfSize")
        info.push_constant('VEC4', "cornerRadii")
        info.push_constant('INT', "shadowPass")
        info.push_constant('INT', "disabledImage")
        info.push_constant('INT', "premultiplied")
        info.push_constant('VEC3', "disabledTint")
        info.sampler(0, 'FLOAT_2D', "image")
        info.vertex_in(0, 'VEC2', "pos")
        info.vertex_in(1, 'VEC2', "texCoord")
        info.vertex_in(2, 'VEC2', "localCoord")
        info.vertex_in(3, 'VEC2', "gradientUV")
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', "fragColor")
        info.vertex_source("""
            void main() {
                uv = texCoord;
                localPosition = localCoord; paintUV = gradientUV;
                gl_Position = transform * vec4(pos, 0.0, 1.0);
            }
        """)
        info.fragment_source(_CANVAS_GRADIENT_GLSL + """
            void main() {
                // Test each arc independently so radii larger than half an edge still clip correctly.
                for (int i = 0; i < 4; ++i) {
                    float cornerRadius = cornerRadii[i];
                    if (cornerRadius <= 0.0) continue;
                    vec2 signToCorner = vec2((i == 1 || i == 2) ? 1.0 : -1.0, i >= 2 ? 1.0 : -1.0);
                    vec2 edge = localPosition * signToCorner - halfSize + cornerRadius;
                    if (edge.x > 0.0 && edge.y > 0.0 && dot(edge, edge) > cornerRadius * cornerRadius) discard;
                }
                vec4 texel = texture(image, uv);
                vec4 paint = tint;
                if (gradientStopCount > 0)
                    paint = canvasGradientColor(canvasGradientFactor(paintUV, gradientGeometry, gradientOrigin));
                fragColor = shadowPass == 1 ? vec4(paint.rgb, texel.a * paint.a) : texel * paint;
                if (disabledImage == 1 && shadowPass == 0) {
                    float alpha = premultiplied == 1 ? fragColor.a : 1.0;
                    vec3 rgb = fragColor.rgb / max(alpha, 0.00001);
                    float level = 0.175 + 0.65 * clamp(dot(rgb, vec3(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
                    vec3 toned = level < 0.5 ? disabledTint * (2.0 * level)
                        : mix(disabledTint, vec3(1.0), 2.0 * level - 1.0);
                    fragColor.rgb = toned * alpha;
                }
            }
        """)
        _canvas_image_shader = gpu.shader.create_from_info(info)
    return _canvas_image_shader


def draw_armory_canvas_callback():
    context = bpy.context
    space = context.space_data
    if not space or space.type != 'NODE_EDITOR' or space.tree_type != 'ArmoryCanvasTreeType':
        return

    ntree = space.edit_tree
    if not ntree or ntree.bl_idname != 'ArmoryCanvasTreeType' or not ntree.show_canvas_overlay:
        return

    region = context.region
    if not region or region.type != 'WINDOW':
        return

    preview_active = ntree.as_pointer() in _canvas_simulations
    started = perf_counter() if ntree.show_viewport_fps and not preview_active else None
    try:
        draw_armory_canvas(ntree, region)
        if started is not None:
            draw_canvas_debug_fps(ntree, region, started)
        if not preview_active:
            draw_canvas_mode_message(ntree, region)
    finally:
        gpu.state.line_width_set(1.0)
        gpu.state.point_size_set(1.0)
        gpu.state.blend_set('NONE')


def draw_armory_canvas(ntree, region):
    global _canvas_draw_cache
    previous = _canvas_draw_cache
    theme = canvas_current_theme(ntree)
    key = region.as_pointer()
    values = (_canvas_pending_transforms.get(key) if
              _canvas_transform_edits.get(key) == ntree.as_pointer() else None)
    cache = canvas_geometry_cache(ntree)
    if values:
        cache = {**cache['topology'], 'topology': cache['topology'], 'corners': {},
                 'groups': {}, 'scroll': {}, 'has_scroll': cache['has_scroll'],
                 'has_fitted_layers': cache['has_fitted_layers'], 'original_scissor': None}
    _canvas_draw_cache = cache
    _canvas_draw_cache['theme'] = theme
    _canvas_draw_cache['image_textures'] = {}
    try:
        with canvas_transform_preview(values):
            draw_armory_canvas_contents(ntree, region)
        if (ntree.show_layer_artboards and ntree.as_pointer() not in _canvas_simulations
                and key not in _canvas_transform_edits and key not in _canvas_marquees):
            draw_canvas_artboards(ntree, region)
    finally:
        canvas_restore_scissor()
        cache.pop('image_textures', None)
        _canvas_draw_cache = previous


def draw_canvas_debug_fps(tree, region, started):
    draw_ms = (perf_counter() - started) * 1000
    key = (region.as_pointer(), tree.as_pointer())
    previous, smooth_interval = _canvas_frame_samples.get(key, (started, None))
    interval = started - previous
    if 0.0 < interval < 0.75:
        smooth_interval = interval if smooth_interval is None else 0.8 * smooth_interval + 0.2 * interval
    else:
        smooth_interval = None
    if len(_canvas_frame_samples) >= 32 and key not in _canvas_frame_samples:
        _canvas_frame_samples.pop(next(iter(_canvas_frame_samples)))
    _canvas_frame_samples[key] = started, smooth_interval
    fps = f"{1 / smooth_interval:.0f}" if smooth_interval else "—"
    label = f"Viewport {fps} FPS   |   Canvas CPU {draw_ms:.1f} ms"
    draw_canvas_viewport_label(label, 14, region.height - 26)


def draw_canvas_mode_message(tree, region):
    layer = canvas_artboard_edit_layer(tree)
    if layer is not None:
        label = f"Editing {layer.element_name} · Esc to exit"
    elif tree.session_uid in _canvas_visibility_isolation:
        label = "Isolate Mode - ESC to exit"
    else:
        return

    blf.size(0, 14)
    width, _ = blf.dimensions(0, label)
    x = max(14, (region.width - width) / 2)
    y = region.height - (48 if tree.show_viewport_fps else 26)
    draw_canvas_viewport_label(label, x, y)


def draw_canvas_viewport_label(label, x, y):
    gpu.state.blend_set('ALPHA')
    blf.size(0, 14)
    blf.enable(0, blf.SHADOW)
    try:
        blf.shadow(0, 3, 0, 0, 0, 1)
        blf.shadow_offset(0, 1, -1)
        blf.position(0, x, y, 0)
        blf.color(0, 1, 1, 1, 1)
        blf.draw(0, label)
    finally:
        blf.disable(0, blf.SHADOW)


def canvas_hierarchy_cache(tree):
    key = tree.session_uid
    cached = _canvas_hierarchies.get(key)
    if cached is not None:
        return cached
    parents = {}
    for link in tree.links:
        if link.from_socket.name == "Parent":
            parents.setdefault(link.from_node, link.to_node)
        elif link.to_socket.name == "Parent":
            parents.setdefault(link.to_node, link.from_node)
    nodes = get_ordered_canvas_nodes(tree)
    children = {}
    for node in nodes:
        parent = parents.get(node)
        if isinstance(parent, ArmoryCanvasNodeBase):
            children.setdefault(parent, []).append(node)
        else:
            parents.pop(node, None)
    for siblings in children.values():
        siblings.sort(key=lambda node: (node.z_order, node.name))
    hierarchy = build_hierarchical_outliner_order(tree, nodes, parents)
    cached = {
        'tree': tree, 'nodes': nodes, 'parents': parents, 'children': children,
        'hierarchy': hierarchy,
        'ranks': {node: rank for rank, (node, _, _) in enumerate(hierarchy)},
        'depths': {node: depth for node, depth, _ in hierarchy},
    }
    if len(_canvas_hierarchies) >= 16:
        oldest = next(iter(_canvas_hierarchies))
        _canvas_hierarchies.pop(oldest)
        _canvas_geometry.pop(oldest, None)
    _canvas_hierarchies[key] = cached
    return cached


def canvas_geometry_cache(tree):
    key = tree.session_uid
    cache = _canvas_geometry.get(key)
    if cache is None:
        hierarchy = canvas_hierarchy_cache(tree)
        cache = {
            **hierarchy, 'topology': hierarchy, 'corners': {}, 'groups': {}, 'scroll': {},
            'has_scroll': any(node.mask_children or canvas_scroll_enabled(node)
                              for node in hierarchy['nodes']),
            'has_fitted_layers': any(
                node.layer_scale_mode == 'ENTIRE' and canvas_is_layer(node, hierarchy['parents'].get)
                for node in hierarchy['nodes']),
            'original_scissor': None,
        }
        _canvas_geometry[key] = cache
    return cache


@lru_cache(maxsize=2048)
def canvas_text_dimensions(font, size, text):
    # Callers set this BLF font to size before using its metrics.
    return blf.dimensions(font, text)


@lru_cache(maxsize=2048)
def canvas_spaced_text(font, size, text, spacing):
    if not spacing:
        return canvas_text_dimensions(font, size, text)[0], ()
    run = []
    offset = width = 0
    for character in text:
        run.append((character, offset))
        advance = canvas_text_dimensions(font, size, character)[0]
        width = max(width, offset + advance)
        offset += max(0, advance + spacing)
    return width, tuple(run)


@lru_cache(maxsize=512)
def canvas_text_paragraphs(font, size, text, multiline, wrap_width, spacing):
    if not multiline and not wrap_width:
        return ((text.replace("\n", " "), 0),)
    lines = []
    for index, paragraph in enumerate(text.split("\n")):
        segments = canvas_wrap_lines(
            paragraph, wrap_width, lambda value: canvas_spaced_text(font, size, value, spacing)[0]
        ) if wrap_width else [paragraph]
        lines.extend((segment, index) for segment in segments)
    return tuple(lines)


def canvas_wrap_lines(text, width, measure):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        words = paragraph.split()
        for word in words:
            candidate = f"{line} {word}" if line else word
            if line and measure(candidate) > width:
                lines.append(line)
                line = ""
                candidate = word
            if measure(candidate) <= width:
                line = candidate
                continue
            chunk = ""
            for character in word:
                if chunk and measure(chunk + character) > width:
                    lines.append(chunk)
                    chunk = ""
                chunk += character
            line = chunk
        lines.append(line)
    return lines


def canvas_slice_axis(source, destination, leading, trailing):
    scale = min(1, source / max(1, leading + trailing))
    leading, trailing = leading * scale, trailing * scale
    shrink = min(1, destination / max(1, leading + trailing))
    return ((0, leading / source, 1 - trailing / source, 1),
            (0, leading * shrink / destination, 1 - trailing * shrink / destination, 1))


def canvas_slice_geometry(corners, image_size, destination_size, borders):
    left, right, top, bottom = borders
    ux, dx = canvas_slice_axis(image_size[0], destination_size[0], left, right)
    uy, dy = canvas_slice_axis(image_size[1], destination_size[1], bottom, top)
    start = Vector(corners[0])
    horizontal, vertical = Vector(corners[1]) - start, Vector(corners[3]) - start
    points, uv = [], []
    for row in range(3):
        for column in range(3):
            if dx[column] >= dx[column + 1] or dy[row] >= dy[row + 1] or ux[column] >= ux[column + 1] or uy[row] >= uy[row + 1]:
                continue
            for x, y in ((column, row), (column + 1, row), (column + 1, row + 1),
                         (column, row), (column + 1, row + 1), (column, row + 1)):
                points.append(tuple(start + horizontal * dx[x] + vertical * dy[y]))
                uv.append((ux[x], uy[y]))
    return points, uv


def canvas_fit_corner_radii(radius, width, height):
    if not isinstance(radius, (tuple, list)):
        return (max(0, min(radius, width / 2, height / 2)),) * 4
    bl, br, tr, tl = radius
    pairs = ((width, bl + br), (width, tl + tr), (height, bl + tl), (height, br + tr))
    scale = min([1] + [limit / total for limit, total in pairs if total > 0])
    return tuple(value * scale for value in radius)


def canvas_rounded_points(corners, radius):
    vertices = [Vector(point) for point in corners]
    width, height = (vertices[1] - vertices[0]).length, (vertices[3] - vertices[0]).length
    radii = canvas_fit_corner_radii(radius, width, height)
    if not any(radii):
        return corners
    result = []
    for i, (corner, r) in enumerate(zip(vertices, radii)):
        if not r:
            result.append(tuple(corner))
            continue
        along = Vector(corners[(i + 1) % 4]) - corner
        across = Vector(corners[i - 1]) - corner
        if along.length == 0 or across.length == 0:
            return corners
        along.normalize()
        across.normalize()
        center = corner + (along + across) * r
        for step in range(9):
            angle = math.pi * step / 16
            result.append(tuple(center - r * (along * math.cos(angle) + across * math.sin(angle))))
    return result


def canvas_scroll_gutters(node, width, height):
    if not canvas_scroll_enabled(node):
        return 0, 0
    scale = canvas_entire_style_scale(node)
    return tuple(min(size - 1, max(1, round(requested * scale))) if enabled else 0
                 for size, requested, enabled in zip((width, height), node.scroll_bar_size, reversed(node.scroll_axes)))


def canvas_scroll_viewport_size(node, width, height):
    right, bottom = canvas_scroll_gutters(node, width, height)
    return width - right, height - bottom


def canvas_scroll_range(node):
    cache = _canvas_draw_cache
    if cache is not None and node in cache['scroll']:
        return cache['scroll'][node]
    width, height = canvas_scroll_viewport_size(node, node.width, node.height)
    scale = canvas_entire_style_scale(node)
    far = [max(size, round(content * scale)) for size, content in zip((width, height), node.scroll_content)]
    lookup = cache['children'] if cache is not None else None

    def visit(parent, x, y, visited):
        children = lookup.get(parent, ()) if lookup is not None else get_direct_children(node.id_data, parent)
        for child in children:
            if not child.visible or child in visited:
                continue
            box = layout_child_box(node.id_data, child)
            if box is None:
                w, h = child.width, child.height
                anchor = canvas_layout_anchor(child)
                x0, y0 = canvas_layout_position(child)
                cx = x0 + round((parent.width - w) * (anchor % 3) / 2)
                cy = y0 + round((parent.height - h) * (anchor // 3) / 2)
            else:
                cx, cy, w, h = box
            if parent.limit_child_margin:
                w, h = child.width, child.height
                cx, cy = child.get_child_margin_position(node.id_data, parent, (w, h))
            cx += x
            cy += y
            scale_x, scale_y = child.offset_scale_xy if (box is not None and parent.layout_use_child_scale
                and canvas_layout_direction(parent) in {'HORIZONTAL', 'VERTICAL'} and not child.offset_visual_only) else (1, 1)
            far[0] = max(far[0], cx + w * (1 + scale_x) / 2)
            far[1] = max(far[1], cy + h * (1 + scale_y) / 2)
            if not child.mask_children and not canvas_scroll_enabled(child):
                visit(child, cx, cy, visited | {child})

    visit(node, 0, 0, {node})
    result = tuple(max(0, far[i] - size) if node.scroll_axes[i] else 0
                   for i, size in enumerate((width, height)))
    if cache is not None:
        cache['scroll'][node] = result
    return result


def canvas_scroll_enabled(node):
    return not canvas_is_layer(node) and int(node.armory_type) in LAYOUT_CONTAINER_TYPES and any(node.scroll_axes)


def canvas_scroll_offset(node):
    offsets = simulation_value(node, "scroll", node.preview_scroll)
    if not canvas_scroll_enabled(node) or not any(offsets):
        return 0, 0
    return tuple(round(min(limit, value)) for limit, value in zip(canvas_scroll_range(node), offsets))


def canvas_scroll_clip(tree, node, *, offsets=None):
    cache = _canvas_draw_cache
    clips = None
    if cache is not None and cache['tree'] == tree:
        if not cache['has_scroll']:
            return None
        if offsets is None:
            clips = cache.setdefault('scroll_clips', {})
            if node in clips:
                return clips[node]
    parent = get_parent_node(node)
    clip = None
    seen = {node}
    while parent is not None and parent not in seen:
        if not canvas_is_layer(parent) and (parent.mask_children or canvas_scroll_enabled(parent)):
            bounds = canvas_scroll_rect(tree, parent, content=True)
            if offsets is not None:
                dx, dy = offsets.get(parent, (0, 0))
                bounds = tuple((lo + delta, hi + delta) for (lo, hi), delta in zip(bounds, (dx, dy)))
            clip = bounds if clip is None else canvas_intersect_bounds(clip, bounds)
        seen.add(parent)
        parent = get_parent_node(parent)
    if clips is not None:
        clips[node] = clip
    return clip


def canvas_has_offset(node):
    return not canvas_is_layer(node) and bool(any(node.offset_position) or node.offset_rotation or tuple(node.offset_scale_xy) != (1, 1))


def canvas_entire_style_scale(node):
    return canvas_layer_scale(node) if canvas_entire_layout_layer(node) is not None else 1


def canvas_layout_visual_offset(node):
    scale = canvas_entire_style_scale(node)
    return tuple(value * scale for value in node.offset_position)


def canvas_interaction_corners(tree, node, *, visual=False):
    cache = _canvas_draw_cache
    if cache is None or cache['tree'] != tree:
        return calculate_interaction_corners(tree, node, visual)
    corners = cache.setdefault('interaction_corners', {})
    key = (node, visual)
    if key not in corners:
        corners[key] = calculate_interaction_corners(tree, node, visual)
    return corners[key]


def calculate_interaction_corners(tree, node, visual):
    corners, center, _ = get_element_corners_view(node, tree)
    if (node.offset_visual_only and not visual) or not canvas_has_offset(node):
        return corners
    center = Vector(center)
    dx, dy = canvas_layout_visual_offset(node)
    scale_x, scale_y = node.offset_scale_xy
    cos_a = math.cos(-node.offset_rotation)
    sin_a = math.sin(-node.offset_rotation)
    origin = center + Vector((dx, -dy))
    return [transform_point((x - center.x) * scale_x, (y - center.y) * scale_y,
                            origin, cos_a, sin_a) for x, y in corners]


def canvas_visible_bounds(tree, node, *, interaction=False):
    corners = canvas_interaction_corners(tree, node) if interaction else get_element_corners_view(node, tree)[0]
    bounds = canvas_bounds(corners)
    clip = canvas_scroll_clip(tree, node)
    if clip is not None:
        bounds = canvas_intersect_bounds(bounds, clip)
    return bounds if all(lo <= hi for lo, hi in bounds) else None


def canvas_point_in_visible_node(tree, node, point, *, interaction=False):
    clip = canvas_scroll_clip(tree, node)
    if clip is not None and not all(lo <= point[axis] <= hi for axis, (lo, hi) in enumerate(clip)):
        return False
    corners = canvas_interaction_corners(tree, node) if interaction else get_element_corners_view(node, tree)[0]
    return point_in_quad(point, corners)


def canvas_restore_scissor():
    if _canvas_draw_cache is None:
        return
    scissor = _canvas_draw_cache.get('original_scissor')
    if scissor is None:
        return
    gpu.state.scissor_set(*scissor)
    gpu.state.scissor_test_set(scissor[2] > 0 and scissor[3] > 0)
    _canvas_draw_cache['original_scissor'] = None


def canvas_image_texture(image):
    # Blender owns the texture. Share its wrapper during one redraw only.
    textures = _canvas_draw_cache.get('image_textures') if _canvas_draw_cache is not None else None
    if textures is None:
        return gpu.texture.from_image(image)
    key = image.as_pointer()
    if key not in textures:
        textures[key] = gpu.texture.from_image(image)
    return textures[key]


def canvas_scroll_rect(tree, node, *, content=False):
    x, y = node.get_world_pos(tree)
    top = canvas_view_top(tree) - y
    width, height = node.width, node.height
    if content:
        width, height = canvas_scroll_viewport_size(node, width, height)
    return (x, x + width), (top - height, top)


def canvas_scroll_bars(tree, node):
    if not canvas_scroll_enabled(node):
        return
    rect = canvas_scroll_rect(tree, node)
    limits = canvas_scroll_range(node)
    offsets = canvas_scroll_offset(node)
    gutters = canvas_scroll_gutters(node, node.width, node.height)
    for axis, limit in enumerate(limits):
        if not node.scroll_axes[axis]:
            continue
        low, high = rect[axis]
        thickness = gutters[1 - axis]
        track = max(1, high - low - gutters[axis])
        handle = min(track, max(thickness, track * track / (track + limit)))
        travel = track - handle
        progress = offsets[axis] / limit if limit else 0
        if axis == 0:
            cross = (rect[1][0], rect[1][0] + thickness)
            bound = (low + travel * progress, low + travel * progress + handle)
            yield axis, ((low, low + track), cross), (bound, cross), travel, limit
        else:
            cross = (rect[0][1] - thickness, rect[0][1])
            bound = (high - travel * progress - handle, high - travel * progress)
            yield axis, (cross, (high - track, high)), (cross, bound), travel, limit


class NODE_OT_armory_canvas_preview_scroll(Operator):
    bl_idname = "node.armory_canvas_preview_scroll"
    bl_label = "Scroll Canvas Preview"

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        if tree is None or not tree.show_canvas_overlay or context.region.type != 'WINDOW':
            return {'PASS_THROUGH'}
        view = context.region.view2d
        point = view.region_to_view(event.mouse_region_x, event.mouse_region_y)
        for node in reversed(canvas_paint_order(tree)):
            if not canvas_scroll_enabled(node) or not node.is_effectively_visible():
                continue
            bounds = canvas_scroll_rect(tree, node)
            clip = canvas_scroll_clip(tree, node)
            if clip is not None:
                bounds = canvas_intersect_bounds(bounds, clip)
            if not all(lo <= point[axis] <= hi for axis, (lo, hi) in enumerate(bounds)):
                continue
            limits = canvas_scroll_range(node)
            axis = 0 if event.shift or not limits[1] else 1
            if not limits[axis]:
                continue
            change = -40 if event.type == 'WHEELUPMOUSE' else 40
            start = canvas_scroll_offset(node)[axis]
            target = max(0, min(limits[axis], start + change))
            if start != target:
                node.preview_scroll[axis] = target
                context.area.tag_redraw()
                return {'FINISHED'}
        return {'PASS_THROUGH'}


def canvas_draw_special_control(shader, node, corners, zoom, variant):
    origin = Vector(corners[0])
    horizontal, vertical = Vector(corners[1]) - origin, Vector(corners[3]) - origin
    width, height = horizontal.length, vertical.length
    if not width or not height:
        return
    def rect(x, y, w, h):
        return [tuple(origin + horizontal * (px / width) + vertical * (py / height))
                for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
    palette = canvas_theme_palette(node.id_data)
    state = canvas_interactive_state(node)
    def fill(points, color):
        draw_reference_fill(shader, points, canvas_preview_ink(node, color))
    session = _canvas_simulations.get(node.id_data.as_pointer()) or {}
    def end_color(side, default):
        if not node.disabled and session.get('hover') == node.name and session.get('hover_end') == side:
            if session.get('pressed') == node.name and session.get('pressed_end') == side:
                return canvas_interactive_color(node, 'pressed')
            return canvas_interactive_color(node, 'hover')
        return canvas_paint_color(node, "end_color") if node.use_end_color else default

    def label(text, left, right, aligned=False):
        if right <= left:
            return
        font = get_blf_font_id(node)
        blf.size(font, max(1, round(min(height * .7, canvas_node_font_size(node, node.id_data) * zoom))))
        tw, th = blf.dimensions(font, text)
        x = (left + right - tw) / 2
        center_height = blf.dimensions(font, '0')[1] if variant == 'STEPPER' else th
        y = (height - center_height) / 2
        if aligned:
            pad = canvas_text_padding(node) * zoom
            if node.alignment == '0':
                x = left + pad
            elif node.alignment == '2':
                x = right - pad - tw
            if node.text_vertical_align == 'TOP':
                y = height - th
            elif node.text_vertical_align == 'BOTTOM':
                y = 0
        point = origin + horizontal * (x / width) + vertical * (y / height)
        draw_canvas_label(node, font, text, point.x, point.y, zoom,
                          reference_text_color(node, int(node.armory_type)), outside=variant == 'SWITCH',
                          angle=math.atan2(horizontal.y, horizontal.x), rotate=aligned or variant == 'SWITCH')
    radius = canvas_preview_radius(node, zoom, 3)
    background = canvas_paint_color(node, "element_color") if node.use_element_color else palette['field']
    if variant == 'STEPPER':
        surface = canvas_rounded_points(corners, radius)
        draw_canvas_surface_shadow(shader, node, surface, zoom)
        fill(surface, background)
        draw_canvas_element_line(shader, node, surface, zoom)
        edge = min(height, width / 3)
        shade = canvas_theme_color(node.id_data, 'BUTTON_COL')
        fill(canvas_rounded_points(rect(0, 0, edge, height), radius), end_color(-1, shade))
        fill(canvas_rounded_points(rect(width - edge, 0, edge, height), radius), end_color(1, shade))
        label("−", 0, edge)
        label(f"{canvas_step_value(node):.7g}", edge, width - edge)
        label("+", width - edge, width)
    else:
        active = simulation_value(node, 'switch', node.get('_preview_switch_value', node.switch_initial))
        track = min(height * .66, width / 2)
        offset = (height - track) / 2
        color = (canvas_paint_color(node, "element_color") if node.use_element_color
                 else palette['switch_active'] if active else palette['normal'])
        surface = canvas_rounded_points(rect(0, offset, track * 2, track),
                                        canvas_preview_radius(node, zoom, track / (2 * zoom)))
        draw_canvas_surface_shadow(shader, node, surface, zoom)
        fill(surface, color)
        draw_canvas_element_line(shader, node, surface, zoom)
        inset = track * .12
        thumb = track - 2 * inset
        fill(canvas_rounded_points(rect(inset + (track if active else 0), offset + inset, thumb, thumb),
                                   thumb / 2), palette['white'])
        label(canvas_preview_label(node), track * 2, width, True)


def draw_canvas_grid(shader, tree, region, width, height, top):
    view = region.view2d
    step = tree.grid_size
    to_region = view.view_to_region
    if abs(to_region(step, 0, clip=False)[0] - to_region(0, 0, clip=False)[0]) < 4:
        return

    divisions = tree.grid_subdivisions if tree.grid_subdivide else 1
    if abs(to_region(step / divisions, 0, clip=False)[0] - to_region(0, 0, clip=False)[0]) < 4:
        divisions = 1
    left, bottom = view.region_to_view(0, 0)
    right, upper = view.region_to_view(region.width, region.height)
    key = (left, bottom, right, upper, region.width, region.height,
           width, height, top, step, divisions, tree.extend_grid)
    region_key = region.as_pointer()
    cached_key, batches = _canvas_grid_batches.get(region_key, (None, ()))
    if key != cached_key:
        interval = step / divisions
        first_x = math.floor(left / interval)
        last_x = math.ceil(right / interval)
        first_y = math.floor((top - upper) / interval)
        last_y = math.ceil((top - bottom) / interval)
        if not tree.extend_grid:
            first_x, last_x = max(1, first_x), min(math.ceil(width / interval) - 1, last_x)
            first_y, last_y = max(1, first_y), min(math.ceil(height / interval) - 1, last_y)
            left, right = 0, width
            bottom, upper = top - height, top

        lines = ([], [])
        for index in range(first_x, last_x + 1):
            x = index * interval
            lines[int(bool(index % divisions))].extend(snap_px_half(to_region(x, y, clip=False)) for y in (bottom, upper))
        for index in range(first_y, last_y + 1):
            y = top - index * interval
            lines[int(bool(index % divisions))].extend(snap_px_half(to_region(x, y, clip=False)) for x in (left, right))
        batches = tuple(batch_for_shader(shader, 'LINES', {"pos": points}) if points else None for points in lines)
        if len(_canvas_grid_batches) >= 16 and region_key not in _canvas_grid_batches:
            _canvas_grid_batches.pop(next(iter(_canvas_grid_batches)))
        _canvas_grid_batches[region_key] = key, batches
    gpu.state.line_width_set(1.0)
    for batch, color in zip(batches[::-1], (tree.grid_sub_color, tree.grid_color)):
        if batch is not None:
            shader.uniform_float("color", display_rgba(color))
            batch.draw(shader)


def draw_canvas_tooltip(tree, node, region, to_reg):
    padding = 8
    font = get_blf_font_id(node)
    size = node.tooltip_text_size or max(10, min(24, canvas_theme_font_size(tree)))
    blf.size(font, size)
    lines = node.tooltip_text.splitlines()
    width = max((blf.dimensions(font, line)[0] for line in lines), default=0)
    texture = None
    image_size = (0, 0)
    image = node.tooltip_image
    if image and all(image.size):
        try:
            texture = canvas_image_texture(image)
            scale = min(1, node.tooltip_image_size / max(image.size))
            image_size = tuple(round(dimension * scale) for dimension in image.size)
        except RuntimeError:
            pass
    width = max(width, image_size[0]) + 2 * padding
    height = len(lines) * (size + 4) + image_size[1] + 2 * padding
    points = [to_reg(*point) for point in canvas_interaction_corners(tree, node)]
    x = max(0, min(region.width - width, min(point[0] for point in points)))
    y = max(0, min(region.height - height, max(point[1] for point in points) + 6))
    gpu.state.blend_set('ALPHA')
    if texture is not None:
        w, h = image_size
        left, bottom = x + padding, y + padding
        image_shader = gpu.shader.from_builtin('IMAGE')
        image_shader.bind()
        image_shader.uniform_sampler("image", texture)
        batch_for_shader(image_shader, 'TRI_FAN', {
            "pos": [(left, bottom), (left + w, bottom), (left + w, bottom + h), (left, bottom + h)],
            "texCoord": [(0, 0), (1, 0), (1, 1), (0, 1)],
        }).draw(image_shader)
    ink = canvas_paint_color(node, "tooltip_text_color")
    for index, line in enumerate(lines, 1):
        draw_canvas_label(node, font, line, x + padding, y + height - padding - index * (size + 4),
                          1, ink, rotate=False)


def canvas_split_fraction(node):
    children = [child for child in get_direct_children(node.id_data, node)
                if child.visible and not child.ignore_parent_layout]
    if len(children) != 2:
        return None
    return simulation_value(node, 'split', children[0].layout_weight / sum(child.layout_weight for child in children))


def canvas_window_title_height(node):
    return min(node.top_bar_height * canvas_entire_style_scale(node), node.height)


def draw_canvas_window_header(shader, tree, node, corners, zoom):
    box = CanvasWidgetGeometry(corners)
    title = min(box.height, canvas_window_title_height(node) * zoom)
    size = max(1, round(canvas_node_font_size(node, tree) * zoom))
    draw_reference_fill(shader, box.box(0, box.height-title, box.width, box.height),
                        canvas_paint_color(node, "top_bar_base") if node.use_top_bar_base else canvas_theme_color(tree, 'BUTTON_COL'))
    font = get_blf_font_id(node)
    blf.size(font, size)
    color = canvas_theme_color(tree, 'BUTTON_TEXT_COL')
    baseline = box.height - (title + size * .65) / 2
    caption = canvas_title_text(node)
    width, height = canvas_text_dimensions(font, size, caption)
    padding = canvas_text_padding(node) * zoom
    available = box.width - title * (2 if node.container_ui == 'WINDOW' else 1)
    x = (padding, (available - width) / 2, available - width - padding)[int(node.alignment)]
    top, bottom = (canvas_layer_pixels(node, value) * zoom for value in node.text_padding_vertical)
    free = title - height - top - bottom
    y = box.height - title + bottom + free * {'BOTTOM': 0, 'MIDDLE': .5, 'TOP': 1}[node.text_vertical_align]
    text_color = canvas_paint_color(node, "color_text") if node.use_text_override else color
    draw_canvas_label(node, font, caption, *box.point(max(0, x), y), zoom, text_color)
    draw_canvas_label(node, font, "×", *box.point(max(0, box.width-title*.7), baseline), zoom, color, rotate=False)
    if node.container_ui == 'WINDOW':
        symbol = "▣" if simulation_value(node, 'maximized', False) else "□"
        draw_canvas_label(node, font, symbol, *box.point(max(0, box.width-title*1.7), baseline), zoom, color, rotate=False)


def canvas_child_margin_guide_corners(tree, node):
    width, height = node.width, node.height
    left, right = canvas_child_margin_content_bounds(node, 0, width)
    top, bottom = canvas_child_margin_content_bounds(node, 1, height)
    scroll_x, scroll_y = canvas_scroll_offset(node)
    center, angle = canvas_element_pose(node, tree)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return [transform_point(x - scroll_x - width / 2, height / 2 - y + scroll_y,
                            center, cos_a, sin_a)
            for x, y in ((left, top), (right, top), (right, bottom), (left, bottom))]


def canvas_layer_artboards(tree):
    """Return each layer's paint order and its offset below the editable canvas."""
    hierarchy = canvas_hierarchy_cache(tree)
    parents = hierarchy['parents']
    boards = {node: [] for node in hierarchy['nodes']
              if canvas_is_layer(node, parents.get) and not node.guide_layer}
    owner = {}
    for node in canvas_paint_order(tree):
        if node in boards:
            owner[node] = node
        else:
            layer = owner.get(parents.get(node))
            if layer is not None:
                owner[node] = layer
                boards[layer].append(node)
    width, height = canvas_preview_size(tree)
    gap = max(72, min(width, height) * 0.18)
    entries = [(layer, (index % 3 * (width + gap), -(index // 3 + 1) * (height + gap)), items)
               for index, (layer, items) in enumerate(boards.items())]
    return entries, owner


_canvas_artboard_edits = {}


def canvas_artboard_edit_layer(tree):
    name = _canvas_artboard_edits.get(tree.session_uid)
    if name is None:
        return None
    node = tree.nodes.get(name)
    return node if isinstance(node, ArmoryCanvasNodeBase) and canvas_is_layer(node) else None


def canvas_artboard_edit_visible(node, layer, parent_of):
    seen = set()
    while node is not None and node not in seen:
        if node == layer:
            return True
        if not node.visible:
            return False
        seen.add(node)
        node = parent_of(node)
    return False


def canvas_artboard_at(tree, point):
    boards, _ = canvas_layer_artboards(tree)
    (left, right), (bottom, top) = canvas_art_bounds(tree)
    x, y = point
    return next((layer for layer, (dx, dy), _ in boards
                 if left + dx <= x <= right + dx and bottom + dy <= y <= top + dy), None)


def canvas_open_artboard(tree, layer):
    if not canvas_is_layer(layer):
        return False
    _canvas_visibility_isolation.pop(tree.session_uid, None)
    _canvas_artboard_edits[tree.session_uid] = layer.name
    layer.outliner_expanded = True
    activate_canvas_node(tree, layer, reveal=True)
    invalidate_canvas_geometry(tree)
    return True


def canvas_artboard_links(tree, owner):
    links = set()
    for source in get_ordered_canvas_nodes(tree):
        if canvas_guide_layer(source) is not None:
            continue
        if source.visible_with_tab:
            tab = canvas_content_tab(source)
            if (tab is not None and tab != source and (tab in owner or source in owner)
                    and canvas_guide_layer(tab) is None):
                links.add((tab, source, 'TAB'))
        for action, name, _ in canvas_click_rules(source):
            target = tree.nodes.get(name)
            if (action != 'NONE' and target is not None and target != source
                    and (source in owner or target in owner) and canvas_guide_layer(target) is None):
                links.add((source, target, action))
    return sorted(links, key=lambda link: (link[0].name, link[1].name, link[2]))


def canvas_artboard_link_bounds(tree, node, owner, offsets):
    bounds = canvas_visible_bounds(tree, node, interaction=True)
    if bounds is None:
        return None
    (left, right), (bottom, top) = bounds
    dx, dy = offsets.get(owner.get(node), (0, 0))
    return ((left + dx, right + dx), (bottom + dy, top + dy))


def canvas_artboard_screen_links(links, owner):
    screens = set()
    for source, target, action in links:
        if action not in {'SHOW', 'OPEN_DIALOG', 'TOGGLE', 'TAB'}:
            continue
        origin, destination = owner.get(source), owner.get(target)
        if origin != destination:
            screens.add((origin, destination))
    return sorted(screens, key=lambda pair: tuple(node.name if node is not None else "" for node in pair))


def draw_canvas_screen_links(tree, view, shader, links, offsets):
    for source, target in links:
        (left, right), (bottom, top) = canvas_art_bounds(tree)
        half_width, half_height = (right - left) / 2, (top - bottom) / 2
        sx, sy = offsets.get(source, (0, 0))
        tx, ty = offsets.get(target, (0, 0))
        a = Vector((left + half_width + sx, bottom + half_height + sy))
        b = Vector((left + half_width + tx, bottom + half_height + ty))
        direction = b - a
        if not direction.length_squared:
            continue
        inset = min(half_width / abs(direction.x) if direction.x else float('inf'),
                    half_height / abs(direction.y) if direction.y else float('inf'))
        start = Vector(view.view_to_region(*(a + inset * direction), clip=False))
        end = Vector(view.view_to_region(*(b - inset * direction), clip=False))
        delta = end - start
        if delta.length < 4:
            continue
        unit = delta.normalized()
        side = Vector((-unit.y, unit.x))
        wing = min(12, delta.length / 3)
        canvas_draw_paint(shader, 'LINES', [start, end, end, end - unit * wing + side * wing / 2,
                          end, end - unit * wing - side * wing / 2], (1.0, 0.78, 0.24, 0.95))


def draw_canvas_artboards(tree, region):
    boards, owner = canvas_layer_artboards(tree)
    if not boards:
        return
    view = region.view2d
    offsets = {layer: offset for layer, offset, _ in boards}
    (left, right), (bottom, top) = canvas_art_bounds(tree)
    view_min = view.region_to_view(0, 0)
    view_max = view.region_to_view(region.width, region.height)
    pixel_step = view.region_to_view(1, 1)
    pad_x, pad_y = (28 * abs(v - lo) for v, lo in zip(pixel_step, view_min))
    for layer, (dx, dy), nodes in boards:
        if (right + dx < view_min[0] - pad_x or left + dx > view_max[0] + pad_x
                or top + dy < view_min[1] - pad_y or bottom + dy > view_max[1] + pad_y):
            continue
        draw_armory_canvas_contents(tree, region, artboard=(layer, (dx, dy), nodes))
    if not (tree.show_artboard_action_links or tree.show_artboard_screen_links):
        return
    links = canvas_artboard_links(tree, owner)
    if not links:
        return
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')
    gpu.state.line_width_set(1.0)
    if tree.show_artboard_screen_links:
        draw_canvas_screen_links(tree, view, shader, canvas_artboard_screen_links(links, owner), offsets)
    if not tree.show_artboard_action_links:
        return
    bounds = {node: canvas_artboard_link_bounds(tree, node, owner, offsets)
              for node in {node for source, target, _ in links for node in (source, target)}}
    colors = {'HIDE': (1.0, 0.53, 0.33, 0.86), 'TOGGLE': (0.75, 0.55, 1.0, 0.9),
              'TAB': (0.55, 0.93, 0.50, 0.9)}
    grouped = {}
    for source, target, action in links:
        grouped.setdefault((source, target), []).append(action)
    for (source, target), actions in grouped.items():
        a_box, b_box = bounds[source], bounds[target]
        if a_box is None or b_box is None:
            continue
        a = Vector([(lo + hi) / 2 for lo, hi in a_box])
        b = Vector([(lo + hi) / 2 for lo, hi in b_box])
        direction = b - a
        if direction.length_squared < 1e-6:
            end_view = Vector((b_box[0][1], b.y))
        else:
            # For a target surrounding its source, point toward its center.
            inset = min((b_box[axis][1] - b_box[axis][0]) / (2 * abs(direction[axis]))
                        for axis in (0, 1) if abs(direction[axis]) > 1e-6)
            end_view = b - direction * inset if inset < 1 else b
        start = Vector(view.view_to_region(*a, clip=False))
        end = Vector(view.view_to_region(*end_view, clip=False))
        delta = end - start
        if delta.length < 4:
            continue
        unit = delta.normalized()
        side = Vector((-unit.y, unit.x))
        wing = min(9, delta.length / 3)
        for index, action in enumerate(actions):
            lane = side * (index - (len(actions) - 1) / 2) * 4
            tip = end + lane
            points = [start + lane, tip, tip, tip - unit * wing + side * wing / 2,
                      tip, tip - unit * wing - side * wing / 2]
            canvas_draw_paint(shader, 'LINES', points, colors.get(action, (0.22, 0.76, 1.0, 0.9)))


_canvas_render_filters = None
_canvas_render_mode = 'STYLED'


def canvas_draw_enabled(prop):
    return _canvas_render_filters is None or getattr(_canvas_render_filters, prop)


@contextmanager
def canvas_render_mode(tree, mode):
    global _canvas_render_filters, _canvas_render_mode
    previous = _canvas_render_filters, _canvas_render_mode
    _canvas_render_mode = mode
    _canvas_render_filters = tree if mode in {'FILTERED', 'FILTERED_WIRE'} else None
    try:
        yield
    finally:
        _canvas_render_filters, _canvas_render_mode = previous


def draw_armory_canvas_contents(ntree, region, *, artboard=None):
    editing = (artboard is None
               and _canvas_transform_edits.get(region.as_pointer()) == ntree.as_pointer())
    mode = canvas_effective_display(ntree, moving=editing)
    with canvas_render_mode(ntree, mode):
        draw_canvas_contents(ntree, region, artboard=artboard, editing=editing)


def draw_canvas_contents(ntree, region, *, artboard=None, editing=False):
    v2d = region.view2d
    cw, height = canvas_preview_size(ntree)
    ch = canvas_view_top(ntree)
    bottom = ch - height

    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.blend_set('ALPHA')

    layer, (board_x, board_y), layer_order = artboard if artboard is not None else (None, (0, 0), ())

    move_offset = (0, 0)

    def to_reg(vx, vy):
        return v2d.view_to_region(vx + board_x + move_offset[0], vy + board_y + move_offset[1], clip=False)

    art_pts = [snap_px(to_reg(0, bottom)), snap_px(to_reg(cw, bottom)), snap_px(to_reg(cw, ch)), snap_px(to_reg(0, ch))]
    region_bounds = ((0, region.width), (0, region.height))
    artboard_clip = None
    if layer is not None:
        artboard_clip = canvas_intersect_bounds(canvas_bounds(art_pts), region_bounds)
        if any(lo >= hi for lo, hi in artboard_clip):
            return
    draw_reference_fill(shader, art_pts, ntree.canvas_bg_color)

    preview = _canvas_simulations.get(ntree.as_pointer())
    if preview is None:
        if layer is None and ntree.show_grid and ntree.grid_size >= 2:
            draw_canvas_grid(shader, ntree, region, cw, height, ch)

        art_loop = [snap_px_half(p) for p in art_pts]
        art_loop.append(art_loop[0])
        gpu.state.line_width_set(1.0)
        canvas_draw_paint(shader, 'LINE_STRIP', art_loop, display_rgba(ntree.canvas_border_color))

        tl_reg = snap_px(to_reg(0, ch))
        font_id = 0
        blf.position(font_id, tl_reg[0], tl_reg[1] + (24 if ntree.show_element_names else 8), 0)
        blf.size(font_id, 13)
        b_col = ntree.canvas_border_color
        blf.color(font_id, *display_rgba(b_col))
        status_suffix = " *" if ntree.is_dirty else ""
        vis_warn = " [CANVAS HIDDEN]" if not ntree.canvas_visible else ""
        grid_info = f" | Grid: {ntree.grid_size}px" if ntree.show_grid else ""
        title = (f"{layer.element_name} [Guide]" if layer.guide_layer else layer.element_name) if layer is not None else (
            f"{ntree.canvas_name} [{int(cw)}x{int(height)}] - {ntree.theme_name}{grid_info}{vis_warn}{status_suffix}")
        blf.draw(font_id, title)
    active_node = ntree.nodes.active
    show_gizmos = ntree.show_gizmos and not ntree.selected_outline_only

    zoom_scale = max(0.15, min(4.0, abs(to_reg(100, 0)[0] - to_reg(0, 0)[0]) / 100.0))

    draw_order = layer_order if layer is not None else canvas_preview_order(ntree, canvas_paint_order(ntree))
    viewport_mode = canvas_effective_display(ntree)
    selected_only = editing and ntree.edit_only_selected and _canvas_render_mode != viewport_mode
    move = None
    if preview is None and layer is None:
        key = region.as_pointer()
        move = _canvas_move_previews.get(key)
        if key in _canvas_marquees or (move is not None and not selected_only and _canvas_render_mode in _CANVAS_WIRE_MODES):
            draw_canvas_drag_shapes(shader, ntree, region, draw_order, to_reg, move)
            return
    offsets = {}
    if move is not None:
        parent_of = _canvas_draw_cache['parents'].get
        for node in draw_order:
            offsets[node] = move['offsets'].get(node) or offsets.get(parent_of(node), (0, 0))
    scissor = None

    def apply_clip(clip):
        nonlocal scissor
        if scissor == clip:
            return clip is None or all(lo < hi for lo, hi in clip)
        scissor = clip
        if clip is None:
            canvas_restore_scissor()
            return True
        (left, right), (bottom, top) = clip
        if left >= right or bottom >= top:
            return False
        if _canvas_draw_cache['original_scissor'] is None:
            _canvas_draw_cache['original_scissor'] = gpu.state.scissor_get()
        origin_x, origin_y, _, _ = gpu.state.viewport_get()
        x, y = math.floor(left), math.floor(bottom)
        width, height = math.ceil(right) - x, math.ceil(top) - y
        gpu.state.scissor_set(int(origin_x) + x, int(origin_y) + y, max(0, width), max(0, height))
        gpu.state.scissor_test_set(True)
        return True

    def clip_node(node):
        clip = canvas_scroll_clip(ntree, node, offsets=offsets if move is not None else None)
        if clip is None:
            return apply_clip(artboard_clip)
        screen = canvas_bounds([to_reg(*point) for point in canvas_box_points(clip)])
        if any(low >= high for low, high in clip):
            return False
        return apply_clip(canvas_intersect_bounds(screen, artboard_clip or region_bounds))

    def draw_scrollbars(node):
        for _, track, thumb, _, _ in canvas_scroll_bars(ntree, node):
            shader.bind()
            for bounds, prop, key in ((track, 'scroll_track_color', 'PANEL_BG_COL'),
                                      (thumb, 'scroll_bar_color', 'ACCENT_HOVER_COL')):
                color = canvas_paint_color(node, prop) if (node.is_property_set(prop)
                    or getattr(node, prop + "_paint") == 'GRAD') else canvas_theme_color(ntree, key)
                points = [to_reg(*point) for point in canvas_box_points(bounds)]
                if bounds == thumb:
                    points = canvas_rounded_points(points, node.scroll_bar_size[0] * zoom_scale / 2)
                draw_reference_fill(shader, points, color)

    def draw_element(node):
        global _canvas_draw_opacity, _canvas_gradient_basis
        if node.opacity <= 0:
            return
        previous = _canvas_draw_opacity, _canvas_gradient_basis
        _canvas_draw_opacity = node.opacity
        _canvas_gradient_basis = None
        try:
            draw_element_parts(node)
        finally:
            _canvas_draw_opacity, _canvas_gradient_basis = previous

    def draw_element_parts(node):
        global _canvas_gradient_basis
        t_int = int(node.armory_type)
        corners_v, center_v, rot_v = get_element_corners_view(node, ntree)
        corners_r = [snap_px(to_reg(x, y)) for (x, y) in corners_v]
        _canvas_gradient_basis = corners_r
        # Clipped text and controls with no overflowing labels have bounded visuals.
        bounded = t_int in {1, 3, 12, 13, 14, 15, 16, 17, 18, 19}
        if t_int in {0, 20}:
            _, angle = canvas_element_pose(node, ntree)
            bounded = abs(math.remainder(angle, 2.0 * math.pi)) < 1e-5
        elif t_int == 2:
            bounded = node.control_variant != 'STEPPER' and not node.text_content
        elif t_int in {10, 11}:
            bounded = not canvas_preview_label(node)
        if t_int in {18, 19} and (node.progress_text_outside or node.progress_value_outside):
            bounded = False
        if bounded and not canvas_has_offset(node):
            margin = 4 + (node.strength + (node.line_thickness if node.line_enabled else 0)) * zoom_scale
            if node.shadow_enabled and canvas_draw_enabled("view_shadows"):
                margin += max(map(abs, node.shadow_offset)) * zoom_scale
            if any(max(p[i] for p in corners_r) < -margin or min(p[i] for p in corners_r) > limit + margin
                   for i, limit in enumerate((region.width, region.height))):
                return

        # BLF and image draws can change render state between elements.
        gpu.state.blend_set('ALPHA')
        shader.bind()
        if t_int in {14, 15, 16, 17, 19}:
            shape_v, is_filled = get_shape_points_view(node, ntree)
            shape_r = [snap_px(to_reg(x, y)) for (x, y) in shape_v]
        else:
            shape_v, shape_r = corners_v, corners_r
            is_filled = t_int not in {0, 3, 13}
        radius = 0
        if t_int in CANVAS_PREVIEW_RADIUS_TYPES and (t_int != 7 or node.radio_style != 'DOT'):
            default_radius = (3 if (t_int in INPUT_OUTLINE_TYPES | {7, 8}
                                   or (t_int == 2 and node.control_variant == 'STEPPER')
                                   or (t_int == 6 and node.control_variant == 'SWITCH'))
                              else 4 if t_int == 2 else 0)
            radius = canvas_preview_radius(node, zoom_scale, default_radius)
            if radius:
                shape_r = canvas_rounded_points(corners_r, radius)
        shape = t_int in CANVAS_SHAPE_TYPES
        if shape:
            is_filled = node.shape_fill

        if t_int == 3:
            if canvas_is_layer(node):
                return
            if node.shape_fill:
                if canvas_scroll_enabled(node) and not (node.use_corner_radii or node.is_property_set('corner_radius')):
                    shape_r = canvas_rounded_points(corners_r, 5 * zoom_scale)
                draw_canvas_shape_surface(shader, node, shape_r, zoom_scale,
                                          fill=canvas_element_color(node, 3))
                draw_canvas_element_line(shader, node, shape_r, zoom_scale)
            elif node.line_enabled:
                draw_canvas_shape_surface(shader, node, shape_r, zoom_scale, outline=True)
            elif preview is None:
                if node.shadow_enabled and canvas_draw_enabled("view_shadows"):
                    draw_reference_empty(shader, [canvas_shadow_position(node, *point, zoom_scale)
                                                  for point in shape_r], zoom_scale, canvas_paint_color(node, "shadow_color"))
                draw_reference_empty(shader, shape_r, zoom_scale,
                                     canvas_paint_color(node, "empty_outline_color") if node.empty_outline_override else canvas_theme_color(ntree, 'SEPARATOR_COL'))
            draw_scrollbars(node)
            if node.container_ui in {'WINDOW', 'MODAL'}:
                draw_canvas_window_header(shader, ntree, node, corners_r, zoom_scale)
            return

        surface = reference_surface(node, t_int)
        state = canvas_interactive_state(node) if t_int in CANVAS_DISABLED_TYPES else 'normal'
        palette = canvas_theme_palette(node.id_data)
        focused = not node.disabled and simulation_value(node, 'focus', node.simulation_focus or (t_int == 11 and node.preview_key_hover))
        if t_int == 2:
            surface = canvas_interactive_color(node, state)
            list_parent = get_parent_node(node)
            selected_row = (list_parent and list_parent.armory_type == '3' and list_parent.container_ui == 'LIST'
                            and simulation_value(list_parent, 'list_row', '') == node.name)
            if state == 'normal' and (canvas_header_selected(node) or selected_row):
                surface = canvas_theme_color(ntree, 'ACCENT_SELECT_COL')
        elif t_int in INPUT_OUTLINE_TYPES and not node.use_element_color:
            surface = palette['field']

        variant = node.control_variant
        if (t_int == 2 and variant == 'STEPPER') or (t_int == 6 and variant == 'SWITCH'):
            canvas_draw_special_control(shader, node, corners_r, zoom_scale, variant)
            return
        if t_int in {6, 7, 8, 9}:
            draw_zui_reference_control(shader, node, t_int, corners_r, zoom_scale)
            return

        if t_int in {18, 19}:
            draw_reference_progress(shader, node, t_int, corners_r, zoom_scale, surface)
            draw_canvas_element_line(shader, node, shape_r, zoom_scale)
            return

        drawn_image = False
        img_db = None
        if canvas_draw_enabled("view_images"):
            img_db = get_canvas_image(node) if t_int == 1 else node.button_image if t_int == 2 else None
        if img_db is not None:
            try:
                gpu_tex = canvas_image_texture(img_db)
                if gpu_tex is not None:
                    img_corners_r = corners_r
                    if t_int == 1 and node.keep_aspect_ratio and not node.slice_enabled:
                        img_w, img_h = img_db.size[0], img_db.size[1]
                        elem_w, elem_h = float(node.width), float(node.height)
                        if img_w > 0 and img_h > 0 and elem_w > 0 and elem_h > 0:
                            img_aspect = img_w / float(img_h)
                            elem_aspect = elem_w / elem_h
                            if img_aspect > elem_aspect:
                                fit_w = elem_w
                                fit_h = elem_w / img_aspect
                            else:
                                fit_h = elem_h
                                fit_w = elem_h * img_aspect

                            off_lx = (elem_w - fit_w) * 0.5
                            off_ly = (elem_h - fit_h) * 0.5

                            center, angle = canvas_element_pose(node, ntree)
                            cos_a, sin_a = math.cos(angle), math.sin(angle)

                            lx0 = -elem_w * 0.5 + off_lx
                            ly0 = -elem_h * 0.5 + off_ly
                            fit_local = [
                                (lx0,         ly0),
                                (lx0 + fit_w, ly0),
                                (lx0 + fit_w, ly0 + fit_h),
                                (lx0,         ly0 + fit_h),
                            ]
                            fit_world = [transform_point(lx, ly, center, cos_a, sin_a) for lx, ly in fit_local]
                            img_corners_r = [snap_px(to_reg(x, y)) for (x, y) in fit_world]

                    is_premul = getattr(img_db, "alpha_mode", 'STRAIGHT') == 'PREMUL'
                    gpu.state.blend_set('ALPHA_PREMULT' if is_premul else 'ALPHA')
                    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
                    paint = surface if t_int == 2 else (
                        canvas_paint_color(node, "element_color") if node.use_element_color else (1, 1, 1, 1))

                    def image_tint(color):
                        r, g, b, a = color
                        alpha = a * node.opacity
                        return (r * alpha, g * alpha, b * alpha, alpha) if is_premul else (r, g, b, alpha)

                    def bind_tint(color, convert):
                        start = tuple(convert(color))
                        img_shader.uniform_float("tint", start)
                        canvas_bind_gradient(img_shader, color.with_colors(start, convert(color.end), convert)
                                             if isinstance(color, CanvasGradient) else start)

                    img_shader = canvas_image_shader()
                    primitive = 'TRI_FAN'
                    if node.slice_enabled and all(img_db.size):
                        img_corners_r, uvs = canvas_slice_geometry(
                            corners_r, img_db.size, (node.width, node.height), node.slice_borders)
                        primitive = 'TRIS'
                    half_size = (0.0, 0.0)
                    clip_radii = (0.0,) * 4
                    local_coords = [(0.0, 0.0)] * len(img_corners_r)
                    if t_int == 2 and radius:
                        geometry = CanvasWidgetGeometry(corners_r)
                        half_size = (geometry.width * .5, geometry.height * .5)
                        clip_radii = canvas_fit_corner_radii(radius, geometry.width, geometry.height)
                        if any(clip_radii):
                            basis = Matrix((geometry.ux, geometry.uy)).transposed().inverted_safe()
                            center = Vector(geometry.point(*half_size))
                            local_coords = [tuple(basis @ (Vector(point) - center)) for point in img_corners_r]
                    batch_img = batch_for_shader(img_shader, primitive, {
                        "pos": img_corners_r, "texCoord": uvs, "localCoord": local_coords,
                        "gradientUV": [canvas_gradient_uv(point) for point in img_corners_r]})
                    img_shader.bind()
                    transform = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
                    img_shader.uniform_sampler("image", gpu_tex)
                    img_shader.uniform_float("halfSize", half_size)
                    img_shader.uniform_float("cornerRadii", clip_radii)
                    img_shader.uniform_int("disabledImage", int(t_int == 2 and node.disabled))
                    img_shader.uniform_int("premultiplied", int(is_premul))
                    img_shader.uniform_float("disabledTint", palette['disabled'][:3])
                    if node.shadow_enabled and canvas_draw_enabled("view_shadows"):
                        dx, dy = canvas_shadow_position(node, 0, 0, zoom_scale)
                        gpu.state.blend_set('ALPHA')
                        img_shader.uniform_float("transform", transform @ Matrix.Translation((dx, dy, 0)))
                        bind_tint(canvas_preview_ink(node, canvas_paint_color(node, "shadow_color")), display_rgba)
                        img_shader.uniform_int("shadowPass", 1)
                        batch_img.draw(img_shader)
                        gpu.state.blend_set('ALPHA_PREMULT' if is_premul else 'ALPHA')
                    img_shader.uniform_float("transform", transform)
                    bind_tint(paint, image_tint)
                    img_shader.uniform_int("shadowPass", 0)
                    batch_img.draw(img_shader)
                    gpu.state.blend_set('ALPHA')
                    drawn_image = True
                    shader.bind()
            except Exception:
                gpu.state.blend_set('ALPHA')
                drawn_image = False

        if t_int == 1 and not drawn_image:
            draw_canvas_surface_shadow(shader, node, canvas_rounded_points(corners_r, 5 * zoom_scale), zoom_scale)
            draw_reference_image(shader, corners_r, zoom_scale,
                                 surface if node.use_element_color else palette['text'], palette['field'])
        elif not drawn_image and t_int != 0:
            if is_filled:
                draw_canvas_shape_surface(shader, node, shape_r, zoom_scale,
                                          fill=canvas_preview_ink(node, surface))
            elif shape:
                draw_canvas_shape_surface(shader, node, shape_r, zoom_scale, outline=True, required=True)
                return
        if t_int in INPUT_OUTLINE_TYPES:
            border = (canvas_interactive_color(node, 'hover') if (focused and t_int == 11) or state in {'hover', 'pressed'} else
                      palette['text'] if focused else palette['normal'])
            if focused and t_int != 11 and not node.disabled:
                border = palette['text']
            draw_thick_closed_loop(shader, shape_r, max(1, 2 * zoom_scale), display_rgba(canvas_preview_ink(node, border)))

        if t_int == 0 and node.text_background:
            draw_reference_fill(shader, corners_r, canvas_paint_color(node, "text_background_color"))
        if not canvas_draw_enabled("view_text"):
            draw_canvas_element_line(shader, node, shape_r, zoom_scale)
            return
        label_txt = canvas_preview_label(node)
        if t_int == 2 and (node.popup_menu or node.header_behavior == 'PANEL'):
            expanded = simulation_value(node, 'expanded', node.panel_open)
            label_txt = ('▾  ' if expanded else '▸  ') + label_txt
        if t_int == 11 and not (node.text_content or node.preview_input_text or simulation_value(node, 'input', '')):
            label_txt = '[ Press Key… ]' if focused else '[ Press any Key ]'
        elif t_int == 10 and not (node.text_content or node.preview_input_text or simulation_value(node, 'input', '')):
            label_txt = 'Type here...'
        elif t_int == 20 and not (node.text_content or node.preview_input_text or simulation_value(node, 'input', '')):
            label_txt = 'Type here...'
        if focused and not node.disabled and t_int in {10, 20}:
            label_txt = str(simulation_value(node, 'input', node.preview_input_text or node.text_content)) + ' |'
        if not label_txt:
            draw_canvas_element_line(shader, node, shape_r, zoom_scale)
            return

        elem_font_id = get_blf_font_id(node) if t_int in TEXT_CAPABLE_TYPES else 0
        base_font_sz = float(canvas_node_font_size(node, ntree)) if t_int in TEXT_CAPABLE_TYPES else 14.0
        font_px = max(1, round(base_font_sz * zoom_scale))
        blf.size(elem_font_id, font_px)

        elem_r_w = math.hypot(corners_r[1][0] - corners_r[0][0], corners_r[1][1] - corners_r[0][1])
        elem_r_h = math.hypot(corners_r[3][0] - corners_r[0][0], corners_r[3][1] - corners_r[0][1])

        pad_x = (canvas_text_padding(node) if t_int in TEXT_CAPABLE_TYPES else 8) * zoom_scale
        align_mode = int(node.alignment)
        _, angle = canvas_element_pose(node, ntree)
        cos_a, sin_a = math.cos(angle), math.sin(angle)

        spacing = node.character_spacing * zoom_scale if t_int in {0, 20} else 0
        wrap_width = 0
        if t_int == 0 and node.wrap_text:
            limit = min(elem_r_w, node.wrap_width * zoom_scale) if node.wrap_width else elem_r_w
            wrap_width = max(1, limit - 2 * pad_x)
        if t_int in {0, 20}:
            lines = canvas_text_paragraphs(elem_font_id, font_px, normalize_text_lines(label_txt),
                                           t_int == 20 or node.multiline, wrap_width, spacing)
        else:
            lines = ((label_txt, 0),)
        font_height = canvas_text_dimensions(elem_font_id, font_px, "Ag")[1]
        line_step = max(font_px, font_height)
        paragraph_gap = 0
        if t_int in {0, 20}:
            line_step = max(1, line_step + node.line_spacing * zoom_scale)
            paragraph_gap = node.paragraph_spacing * zoom_scale
        glyph_height = font_height if len(lines) > 1 else canvas_text_dimensions(elem_font_id, font_px, lines[0][0])[1]
        line_span = (len(lines) - 1) * line_step + lines[-1][1] * paragraph_gap
        top, bottom = (canvas_layer_pixels(node, value) * zoom_scale for value in node.text_padding_vertical)
        vertical = node.text_vertical_align if t_int in TEXT_LAYOUT_TYPES else 'MIDDLE'
        top_y = elem_r_h - top - glyph_height
        free = max(0, top_y - bottom - line_span)
        first_y = top_y - free * {'TOP': 0, 'MIDDLE': .5, 'BOTTOM': 1}[vertical]
        if t_int in {10, 11}:
            anchor = canvas_text_dimensions(elem_font_id, font_px, "Å")[1]
            combined = canvas_text_dimensions(elem_font_id, font_px, "Å" + label_txt)[1]
            first_y += max(0, combined - anchor)

        placeholder = t_int in {10, 11, 20} and not focused and not simulation_value(
            node, 'input', node.preview_input_text)
        text_color = reference_text_color(node, t_int)
        if not node.use_text_override:
            if t_int == 11 and focused:
                text_color = palette['hover']
            elif placeholder:
                text_color = palette['muted']
        blf.color(elem_font_id, *display_rgba(text_color))
        clip_text = t_int in {0, 20} and not node.text_rotation and abs(math.remainder(angle, 2.0 * math.pi)) < 1e-5
        if clip_text:
            blf.clipping(elem_font_id, min(p[0] for p in corners_r), min(p[1] for p in corners_r),
                         max(p[0] for p in corners_r), max(p[1] for p in corners_r))
            blf.enable(elem_font_id, blf.CLIPPING)
        try:
            for index, (line_text, paragraph) in enumerate(lines):
                line_width, run = canvas_spaced_text(elem_font_id, font_px, line_text, spacing)
                if align_mode == 1:
                    line_x = (elem_r_w - line_width) * 0.5
                elif align_mode == 2:
                    line_x = elem_r_w - line_width - pad_x
                else:
                    line_x = pad_x
                line_y = first_y - index * line_step - paragraph * paragraph_gap
                tx = round(corners_r[0][0] + line_x * cos_a - line_y * sin_a)
                ty = round(corners_r[0][1] + line_x * sin_a + line_y * cos_a)
                draw_canvas_label(node, elem_font_id, line_text, tx, ty, zoom_scale, text_color,
                                  outside=t_int == 0, text_run=run, text_width=line_width, angle=angle)
        finally:
            if clip_text:
                blf.disable(elem_font_id, blf.CLIPPING)

        draw_canvas_element_line(shader, node, shape_r, zoom_scale)


    def draw_element_in_mode(node):
        if _canvas_render_mode in _CANVAS_WIRE_MODES:
            if not canvas_is_layer(node) and (canvas_filter_element(node) or canvas_show_placeholder()):
                points = canvas_interaction_corners(ntree, node, visual=True)
                if canvas_filter_element(node) and int(node.armory_type) in {14, 15, 16, 17, 19} and not canvas_has_offset(node):
                    points, _ = get_shape_points_view(node, ntree)
                ink = (display_rgba(canvas_main_color(node)) if ntree.wireframe_color_mode == 'ELEMENT'
                       else tuple(ntree.wireframe_color))
                canvas_draw_paint(shader, 'LINE_STRIP', [to_reg(*p) for p in (*points, points[0])], ink)
            return
        if not canvas_filter_element(node):
            if canvas_show_placeholder() and not canvas_is_layer(node) and node.opacity > 0:
                bounds = canvas_bounds(canvas_interaction_corners(ntree, node, visual=True))
                draw_reference_fill(shader, [to_reg(*p) for p in canvas_box_points(bounds)],
                                    canvas_main_color(node, opacity=node.opacity))
            return
        if not canvas_has_offset(node):
            draw_element(node)
            return
        _, center, _ = get_element_corners_view(node, ntree)
        x, y = to_reg(*center)
        dx, dy = canvas_layout_visual_offset(node)
        zoom_x = (to_reg(center[0] + 100, center[1])[0] - x) / 100
        zoom_y = (to_reg(center[0], center[1] + 100)[1] - y) / 100
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(
                Matrix.Translation((x + dx * zoom_x, y - dy * zoom_y, 0))
                @ Matrix.Rotation(-node.offset_rotation, 4, 'Z')
                @ Matrix.Diagonal((*node.offset_scale_xy, 1, 1))
                @ Matrix.Translation((-x, -y, 0)))
            draw_element(node)

    active_modal = canvas_preview_modal(ntree) if preview is not None else None
    board_visibility = {layer: True}
    wireframe = not selected_only and _canvas_render_mode in _CANVAS_WIRE_MODES
    if wireframe:
        draw_canvas_outline_shapes(shader, ntree, region, draw_order, to_reg, layer=layer)
    for node in () if wireframe else draw_order:
        if layer is None:
            visible = node.is_effectively_visible()
        else:
            visible = node.visible and board_visibility.get(get_parent_node(node), False)
            board_visibility[node] = visible
        if not visible:
            continue
        if node == active_modal and node.modal_backdrop_enabled:
            apply_clip(None)
            tint = canvas_paint_color(node, "modal_backdrop_color") if node.use_modal_backdrop_color else (0, 0, 0, .45)
            if isinstance(tint, CanvasGradient):
                tint = tint.with_colors((*tint[:3], tint[3] * node.opacity),
                                        (*tint.end[:3], tint.end[3] * node.opacity),
                                        lambda ink: (*ink[:3], ink[3] * node.opacity))
            else:
                tint = (*tint[:3], tint[3] * node.opacity)
            # Font drawing can change GPU blend state before the backdrop pass.
            gpu.state.blend_set('ALPHA')
            draw_reference_fill(shader, art_pts, tint)
        move_offset = (0, 0)
        if not clip_node(node):
            continue
        move_offset = offsets.get(node, (0, 0))
        if selected_only and not node.select:
            with canvas_render_mode(ntree, viewport_mode):
                draw_element_in_mode(node)
        else:
            draw_element_in_mode(node)

    move_offset = (0, 0)
    apply_clip(None)
    if layer is not None:
        return
    if editing:
        draw_canvas_selection_overlays(shader, region)
        return

    if preview is not None:
        if preview.get('tooltip') and not preview.get('pressed'):
            tooltip = ntree.nodes.get(preview['tooltip'])
            if tooltip:
                draw_canvas_tooltip(ntree, tooltip, region, to_reg)
        return

    if (ntree.show_element_names and isinstance(active_node, ArmoryCanvasNodeBase)
            and active_node.select and active_node.is_effectively_visible()
            and active_node.element_name and clip_node(active_node)):
        font = 0
        corners, _, _ = get_element_corners_view(active_node, ntree)
        points = [to_reg(*corner) for corner in corners]
        x = min(point[0] for point in points)
        y = max(point[1] for point in points) + 4
        blf.size(font, 12)
        name = active_node.element_name
        if (x <= region.width + 4 and -20 <= y <= region.height + 16
                and (x >= 0 or x + canvas_text_dimensions(font, 12, name)[0] >= -4)):
            blf.enable(font, blf.SHADOW)
            try:
                blf.shadow(font, 3, 0.0, 0.0, 0.0, 1.0)
                blf.shadow_offset(font, 1, -1)
                blf.color(font, 1.0, 1.0, 1.0, 1.0)
                blf.position(font, x, y, 0)
                blf.draw(font, name)
            finally:
                blf.disable(font, blf.SHADOW)
    apply_clip(None)

    gpu.state.blend_set('ALPHA')
    shader.bind()
    if ntree.selected_outline_only:
        for node in canvas_selected_nodes(ntree):
            if node.is_effectively_visible() and clip_node(node):
                points = [to_reg(*point) for point in canvas_interaction_corners(ntree, node)]
                shader.bind()
                shader.uniform_float("color", display_rgba(ntree.selected_outline_color))
                gpu.state.line_width_set(1.0)
                batch_for_shader(shader, 'LINE_STRIP', {"pos": points + points[:1]}).draw(shader)
        apply_clip(None)
    if (isinstance(active_node, ArmoryCanvasNodeBase)
            and active_node.select and active_node.limit_child_margin and active_node.show_child_margin_guide
            and active_node.is_effectively_visible() and clip_node(active_node)):
        visible = True
        if canvas_scroll_enabled(active_node):
            clip = canvas_scroll_rect(ntree, active_node, content=True)
            screen = canvas_bounds([to_reg(*point) for point in canvas_box_points(clip)])
            visible = apply_clip(canvas_intersect_bounds(screen, scissor or region_bounds))
        if visible:
            points = [to_reg(*point) for point in canvas_child_margin_guide_corners(ntree, active_node)]
            shader.bind()
            shader.uniform_float("color", display_rgba((.18, .8, 1.0, .95)))
            gpu.state.line_width_set(1.0)
            batch_for_shader(shader, 'LINE_STRIP', {"pos": points + points[:1]}).draw(shader)
        apply_clip(None)

    selected, scalable, scale_quad = canvas_scale_selection(ntree) if show_gizmos else ((), (), ())
    multi_scale = len(selected) > 1
    if (show_gizmos and not multi_scale and isinstance(active_node, ArmoryCanvasNodeBase)
            and active_node.select and not element_selection_locked(active_node)
            and active_node.is_effectively_visible() and clip_node(active_node)):
        corners_v, center_v, rot_v = get_element_corners_view(active_node, ntree)
        corners_r = [snap_px(to_reg(x, y)) for (x, y) in corners_v]
        center_r = snap_px(to_reg(*center_v))

        anchor_points = canvas_anchor_gizmo_points(active_node, ntree, corners_v)
        if anchor_points is not None:
            anc_r, element_r = (snap_px_half(to_reg(*point)) for point in anchor_points)
            apply_clip(None)
            shader.bind()
            shader.uniform_float("color", (0.2, 0.7, 1.0, 0.85))
            gpu.state.line_width_set(1.0)
            batch_for_shader(shader, 'LINES', {"pos": [anc_r, element_r]}).draw(shader)
            draw_square_handle(shader, anc_r, 3.5, (0.2, 0.8, 1.0, 1.0), (0.05, 0.25, 0.4, 1.0))
            clip_node(active_node)

        if not (active_node.group_locked and node_has_children(active_node)):
            rot_r = snap_px(to_reg(*rot_v))
            top_mid_r = snap_px_half((
                (corners_r[2][0] + corners_r[3][0]) * 0.5,
                (corners_r[2][1] + corners_r[3][1]) * 0.5
            ))
            batch_stem = batch_for_shader(shader, 'LINES', {"pos": [top_mid_r, snap_px_half(rot_r)]})
            shader.uniform_float("color", (0.1, 0.85, 0.3, 1.0))
            batch_stem.draw(shader)

            for cr in corners_r if any(canvas_resize_axes(active_node)) else ():
                draw_square_handle(shader, cr, 5.0, (1.0, 1.0, 1.0, 1.0), (1.0, 0.45, 0.0, 1.0))

            draw_square_handle(shader, rot_r, 5.0, (0.2, 0.95, 0.4, 1.0), (0.05, 0.35, 0.1, 1.0))
            draw_square_handle(shader, center_r, 4.0, (1.0, 0.75, 0.0, 0.95), (0.2, 0.2, 0.2, 1.0))

        x, y = snap_px_half(to_reg(*canvas_pivot_view(active_node, ntree)))
        cross = [(x - 7, y), (x + 7, y), (x, y - 7), (x, y + 7)]
        batch = batch_for_shader(shader, 'LINES', {"pos": cross})
        gpu.state.line_width_set(4.0)
        shader.uniform_float("color", (0.12, 0.02, 0.02, 1.0))
        batch.draw(shader)
        gpu.state.line_width_set(2.0)
        shader.uniform_float("color", (1.0, 0.12, 0.12, 1.0))
        batch.draw(shader)
        gpu.state.line_width_set(1.0)

    apply_clip(None)
    if ntree.show_safe_area:
        left, right, top, base = ntree.safe_area_percent
        x0, x1 = cw * left / 100, cw * (1 - right / 100)
        y0, y1 = bottom + height * base / 100, ch - height * top / 100
        points = [to_reg(x0, y0), to_reg(x1, y0), to_reg(x1, y1), to_reg(x0, y1)]
        canvas_draw_paint(shader, 'LINE_STRIP', points + points[:1], (0.25, 0.85, 0.80, 0.9))
    if preview and preview.get('nav_active'):
        focus = ntree.nodes.get(preview.get('nav_focus', ''))
        if focus is not None and focus.is_effectively_visible():
            bounds = canvas_visible_bounds(ntree, focus, interaction=True)
            if bounds is not None:
                (left, right), (bottom, top) = bounds
                points = [to_reg(left, bottom), to_reg(right, bottom), to_reg(right, top), to_reg(left, top)]
                canvas_draw_paint(shader, 'LINE_STRIP', points + points[:1], (0.2, 0.8, 1.0, 1.0))
    draw_canvas_selection_overlays(shader, region)

    target = canvas_active_gradient_tool(ntree)
    if target is not None:
        node, slot = target
        draw_canvas_gradient_tool(shader, ntree, node, slot, v2d)

    if show_gizmos:
        if scale_quad:
            draw_canvas_scale_controls(shader, ntree, v2d, scale_quad, multi_scale, scalable)
        target = parent_gizmo_position(ntree, active_node, v2d)
        if target is not None:
            _, point = target
            draw_square_handle(shader, point, 6.0, (0.48, 0.25, 0.9, 1.0), (0.19, 0.07, 0.4, 1.0))
        for node, center in canvas_group_badges(ntree, v2d, draw_order):
            draw_group_lock_badge(shader, center, node.children_locked or node.group_locked, node.group_locked)
        center = snap_px(to_reg(cw, bottom))
        draw_square_handle(shader, center, 6.0, (0.2, 0.8, 1.0, 1.0), (0.05, 0.25, 0.4, 1.0))


CANVAS_SCALE_COLOR = (1.0, 0.55, 0.0, 1.0)


def canvas_resize_axes(node):
    if canvas_is_layer(node):
        return False, False
    parent = active_layout_parent(node)
    if parent is None or parent.layout_use_child_scale and parent.radio_layout_mode != 'GRID':
        return True, True
    if parent.radio_layout_mode == 'GRID':
        return False, False
    controlled = list(parent.layout_control_size)
    if parent.layout_weighted:
        controlled[int(parent.radio_layout_mode == 'VERTICAL')] = True
    return tuple(not value for value in controlled)


def canvas_scale_selection(tree):
    selected = [node for node in canvas_selected_nodes(tree)
                if node.is_effectively_visible() and not canvas_is_layer(node) and not node.group_locked]
    if not selected:
        return (), (), ()
    if len(selected) > 1:
        quad = canvas_box_points(canvas_union_bounds([
            canvas_bounds(get_element_corners_view(node, tree)[0]) for node in selected]))
    else:
        quad = get_element_corners_view(selected[0], tree)[0]
    movable = [node for node in canvas_selection_roots(tree, selected) if any(canvas_resize_axes(node))]
    return selected, movable, tuple(map(Vector, quad))


def canvas_scale_controls(quad, view):
    corners = [Vector(view.view_to_region(*point, clip=False)) for point in quad]
    edges = [(corners[i] + corners[(i + 1) % 4]) * .5 for i in range(4)]
    top = edges[2]
    circles = [top + Vector((offset, 18)) for offset in (-10, 10)]
    return corners, edges, circles


def draw_canvas_scale_controls(shader, tree, view, quad, multi, scalable):
    corners, edges, circles = canvas_scale_controls(quad, view)
    shader.uniform_float("color", CANVAS_SCALE_COLOR)
    batch_for_shader(shader, 'LINE_STRIP', {"pos": corners + corners[:1]}).draw(shader)
    if multi and scalable:
        for corner in corners:
            draw_square_handle(shader, corner, 4, (1, 1, 1, 1), CANVAS_SCALE_COLOR)
    lines = ([], [])
    editable = [any(canvas_resize_axes(node)[axis] for node in scalable) for axis in range(2)]
    for i, center in enumerate(edges):
        direction = corners[(i + 1) % 4] - corners[i]
        if direction.length > 0:
            half = direction.normalized() * min(7, direction.length * .25)
            lines[int(editable[1 - i % 2])].extend((center - half, center + half))
    for points, color in zip(lines, ((.65, .65, .65, .8), CANVAS_SCALE_COLOR)):
        if points:
            shader.uniform_float("color", color)
            gpu.state.line_width_set(3)
            batch_for_shader(shader, 'LINES', {"pos": points}).draw(shader)
            gpu.state.line_width_set(1)
    if multi:
        for mode, center, color in zip((True, False), circles,
                                       ((.68, .38, 1, 1), (.27, .9, .44, 1))):
            active = tree.proportional_gizmo_scale == mode
            ring = [center + Vector((math.cos(i * math.tau / 16), math.sin(i * math.tau / 16)))
                    * (5 if active else 4) for i in range(16)]
            shader.uniform_float("color", color)
            batch_for_shader(shader, 'TRI_FAN', {"pos": ring}).draw(shader)
            if active:
                shader.uniform_float("color", (1, 1, 1, 1))
                batch_for_shader(shader, 'LINE_STRIP', {"pos": ring + ring[:1]}).draw(shader)


def canvas_reposition_visual_center(tree, node, target, *, preserve_lock=True):
    center, angle = canvas_element_pose(node, tree)
    delta = Vector(target) - center
    parent_angle = angle + node.rotation
    local = transform_point(delta.x, delta.y, Vector((0, 0)),
                            math.cos(parent_angle), -math.sin(parent_angle))
    x, y = node.pos_x + round(local[0]), node.pos_y - round(local[1])
    if preserve_lock:
        set_canvas_transform(node, pos_x=x, pos_y=y)
    else:
        node.pos_x, node.pos_y = x, y


def canvas_selected_nodes(tree):
    return [node for node in get_ordered_canvas_nodes(tree)
            if node.select and not element_selection_locked(node)]


def reveal_canvas_hierarchy_node(node):
    visited = {node}
    parent = get_parent_node(node)
    while parent is not None and parent not in visited:
        visited.add(parent)
        if not parent.outliner_expanded:
            parent.outliner_expanded = True
        parent = get_parent_node(parent)


def activate_canvas_node(tree, node, *, exclusive=True, reveal=False):
    if exclusive:
        for other in tree.nodes:
            if other != node and other.select:
                other.select = False
    tree.nodes.active = node
    if node is not None:
        if not node.select:
            node.select = True
        if reveal:
            reveal_canvas_hierarchy_node(node)
    sync_active_element_index(tree, node)


def parent_gizmo_position(tree, node, v2d):
    if not isinstance(node, ArmoryCanvasNodeBase) or not node.select or not node.is_effectively_visible():
        return None
    parent = get_parent_node(node)
    if parent is None or element_selection_locked(parent):
        return None
    corners, _, _ = get_element_corners_view(node, tree)
    x, y = v2d.view_to_region(*corners[3], clip=False)
    return parent, (x - 16, y + 12)


# -------------------------------------------------------------------------
# 5. Interactive Modal Gizmo Operator
# -------------------------------------------------------------------------
_canvas_guides = {}
_canvas_marquees = {}
_canvas_move_previews = {}
_canvas_transform_edits = {}
_canvas_pending_transforms = {}
_canvas_transform_values = None


@contextmanager
def canvas_transform_preview(values):
    global _canvas_transform_values
    previous = _canvas_transform_values
    _canvas_transform_values = values
    try:
        yield
    finally:
        _canvas_transform_values = previous


def canvas_transform_value(node, key, default, *, preview=True):
    if preview and _canvas_transform_values is not None:
        values = _canvas_transform_values.get(node)
        if values is not None and key in values:
            return values[key]
    return node.get(key, default)


def canvas_transform_rotation(node):
    return canvas_transform_value(node, 'rotation', 0.0)



@contextmanager
def canvas_geometry_scope(tree):
    global _canvas_draw_cache
    previous = _canvas_draw_cache
    _canvas_draw_cache = canvas_geometry_cache(tree)
    try:
        yield
    finally:
        _canvas_draw_cache = previous


def canvas_show_placeholder():
    return _canvas_render_mode == 'BOXES' or (
        _canvas_render_filters is not None and _canvas_render_filters.view_placeholders)


def canvas_filter_element(node):
    if _canvas_render_mode == 'BOXES':
        return False
    kind = int(node.armory_type)
    if kind == 1:
        return canvas_draw_enabled("view_images")
    if kind == 0:
        return canvas_draw_enabled("view_text")
    if kind in {12, 13, 14, 15, 16, 17}:
        return canvas_draw_enabled("view_shapes")
    return True


def draw_canvas_drag_shapes(shader, tree, region, order, to_region, move):
    draw_canvas_outline_shapes(shader, tree, region, order, to_region, move=move)
    draw_canvas_selection_overlays(shader, region)


def canvas_main_color(node, *, opacity=1):
    kind = int(node.armory_type)
    ink = reference_text_color(node, kind) if kind == 0 else reference_surface(node, kind)
    return (*ink[:3], ink[3] * opacity)


def draw_canvas_outline_shapes(shader, tree, region, order, to_region, *, move=None, layer=None):
    cache = _canvas_draw_cache
    roots = move['roots'] if move else ()
    filters = (_canvas_render_mode, tree.view_shapes, tree.view_images,
               tree.view_text, tree.view_placeholders)
    key = (tuple(roots), layer, filters, tree.wireframe_color_mode, tuple(tree.wireframe_color), tree.theme_name)
    cached = cache.setdefault('outline_shapes', {})
    if key not in cached:
        if len(cached) >= 16:
            cached.pop(next(iter(cached)))
        owners, shapes = {}, {}
        board_visibility = {layer: True}
        parent_of = cache['parents'].get
        for node in order:
            owner = node if node in roots else owners.get(parent_of(node))
            owners[node] = owner
            if layer is None:
                visible = node.is_effectively_visible(parent_of)
            else:
                visible = node.visible and board_visibility.get(parent_of(node), False)
                board_visibility[node] = visible
            shown = canvas_filter_element(node)
            if not visible or canvas_is_layer(node, parent_of) or (not shown and not canvas_show_placeholder()):
                continue
            bounds = canvas_visible_bounds(tree, node)
            if bounds is None:
                continue
            if shown and int(node.armory_type) in {14, 15, 16, 17, 19} and canvas_scroll_clip(tree, node) is None:
                points, _ = get_shape_points_view(node, tree)
            else:
                points = canvas_box_points(bounds)
            vertices, colors = shapes.setdefault(owner, ([], []))
            edges = [point for edge in zip(points, points[1:] + points[:1]) for point in edge]
            ink = display_rgba(canvas_main_color(node)) if tree.wireframe_color_mode == 'ELEMENT' else tuple(tree.wireframe_color)
            vertices.extend(edges)
            colors.extend([ink] * len(edges))
        cached[key] = shapes

    shader = gpu.shader.from_builtin('SMOOTH_COLOR')
    if move is None:
        points, colors = cached[key].get(None, ((), ()))
        if not points:
            return
        batches = cache.setdefault('outline_batches', {})
        view = region.view2d
        stamp = (region.as_pointer(), view.region_to_view(0, 0),
                 view.region_to_view(region.width, region.height))
        previous = batches.get(key)
        if previous is None or previous[0] != stamp:
            if len(batches) >= 16 and key not in batches:
                batches.pop(next(iter(batches)))
            previous = (stamp, batch_for_shader(shader, 'LINES',
                        {'pos': [to_region(*point) for point in points], 'color': colors}))
            batches[key] = previous
        previous[1].draw(shader)
        return

    points, colors = [], []
    for owner, (vertices, inks) in cached[key].items():
        dx, dy = move['offsets'].get(owner, (0, 0))
        points.extend(to_region(x + dx, y + dy) for x, y in vertices)
        colors.extend(inks)
    if points:
        batch_for_shader(shader, 'LINES', {'pos': points, 'color': colors}).draw(shader)


def canvas_bounds(points):
    return tuple((min(point[axis] for point in points), max(point[axis] for point in points))
                 for axis in range(2))


def canvas_union_bounds(boxes):
    return tuple((min(box[axis][0] for box in boxes), max(box[axis][1] for box in boxes))
                 for axis in range(2))


def canvas_box_points(bounds):
    (x0, x1), (y0, y1) = bounds
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def canvas_intersect_bounds(a, b):
    return tuple((max(a[axis][0], b[axis][0]), min(a[axis][1], b[axis][1])) for axis in range(2))


def canvas_quad_intersects_box(quad, bounds):
    box = canvas_box_points(bounds)
    for i in (0, 1):
        x0, y0 = quad[i]
        x1, y1 = quad[i + 1]
        normal = (y1 - y0, x0 - x1)
        first = [x * normal[0] + y * normal[1] for x, y in quad]
        second = [x * normal[0] + y * normal[1] for x, y in box]
        if max(first) < min(second) or max(second) < min(first):
            return False
    return True


def canvas_art_bounds(tree):
    width, height = canvas_preview_size(tree)
    top = canvas_view_top(tree)
    return ((0, width), (top - height, top))


def canvas_selection_roots(tree, selected):
    selected_set = set(selected)
    parent_of = canvas_hierarchy_cache(tree)['parents'].get
    roots = []
    for node in selected:
        seen = {node}
        parent = parent_of(node)
        while parent is not None and parent not in seen and parent not in selected_set:
            seen.add(parent)
            parent = parent_of(parent)
        if parent is None or parent in seen:
            roots.append(node)
    return roots


def canvas_movable_selection(tree):
    selected = [node for node in canvas_selected_nodes(tree) if node.is_effectively_visible()
                and not canvas_position_locked(node) and active_layout_parent(node) is None]
    return canvas_selection_roots(tree, selected)


def canvas_snap_targets(tree, moving):
    moved = set(moving)
    cache = canvas_hierarchy_cache(tree)
    parent_of = cache['parents'].get
    parents = {parent_of(node) for node in moved}
    sources = [canvas_art_bounds(tree)]
    for node in cache['nodes']:
        if node in moved or (node not in parents and parent_of(node) not in parents):
            continue
        if (node.is_effectively_visible(parent_of)
                and not any(is_ancestor_of(root, node, parent_of) for root in moved)):
            sources.append(canvas_bounds(get_element_corners_view(node, tree)[0]))
    return sources


def set_canvas_transform(node, **values):
    changed = False
    if canvas_is_layer(node):
        return False
    for name, value in values.items():
        if name in ('pos_x', 'pos_y') and canvas_position_locked(node):
            continue
        if name in ('width', 'height'):
            value = max(1, int(value))
            bit = 1 if name == 'width' else 2
            if canvas_layer_pixels(node, node.get(name, 150 if name == 'width' else 48)) == value:
                if not node.get('_stretch_mode', 0) & bit or active_layout_parent(node) is not None:
                    continue
                offset = value - canvas_container_size(node, name, {node})
                if canvas_layer_pixels(node, node.get('_stretch_' + name, 0)) == offset:
                    continue
        else:
            old = getattr(node, name)
            if old == value or (name == 'rotation' and math.isclose(old, value, rel_tol=0.0, abs_tol=1e-6)):
                continue
        if _canvas_transform_values is None:
            setattr(node, name, value)
        else:
            values = _canvas_transform_values.setdefault(node, {})
            scale = canvas_layer_scale(node)
            values[name] = value if name == 'rotation' or scale == 1 else value / scale
            if name in ('width', 'height') and node.get('_stretch_mode', 0) & bit and active_layout_parent(node) is None:
                offset = value - canvas_container_size(node, name, {node})
                values['_stretch_' + name] = offset / scale
        changed = True
    return changed


def canvas_alignment_snap(tree, region, bounds, delta, targets, axis=None, bypass=False):
    key = region.as_pointer()
    _canvas_guides.pop(key, None)
    if not tree.smart_snap or bypass:
        return delta, (False, False)
    view = region.view2d
    start, end = view.region_to_view(0, 0), view.region_to_view(1, 1)
    moving = tuple((low + delta[i], high + delta[i]) for i, (low, high) in enumerate(bounds))
    corrections = [0.0, 0.0]
    guides = []
    snapped = [False, False]
    for dimension, label in enumerate(('X', 'Y')):
        if axis is not None and axis != label:
            continue
        threshold = abs(end[dimension] - start[dimension]) * tree.smart_snap_distance
        low, high = moving[dimension]
        anchors = (low, (low + high) * 0.5, high)
        best = None
        for target in targets:
            low, high = target[dimension]
            for match in (low, (low + high) * 0.5, high):
                for value in anchors:
                    difference = match - value
                    if abs(difference) <= threshold and (best is None or abs(difference) < abs(best[0])):
                        best = difference, match, target
        if best is not None:
            corrections[dimension], match, target = best
            snapped[dimension] = True
            other = 1 - dimension
            low = min(moving[other][0], target[other][0])
            high = max(moving[other][1], target[other][1])
            guides.append((dimension, match, low, high))
    _canvas_guides[key] = guides
    return delta + Vector(corrections), snapped


def canvas_snap_scale_factor(tree, region, bounds, pivot, factor, targets, axis=None, bypass=False):
    """Choose the closest reachable edge or center while preserving the scale pivot."""
    key = region.as_pointer()
    _canvas_guides.pop(key, None)
    if not tree.smart_snap or bypass:
        return factor, False
    view = region.view2d
    origin, pixel = view.region_to_view(0, 0), view.region_to_view(1, 1)
    best = None
    for i, label in enumerate(('X','Y')):
        if axis and axis != label:
            continue
        size = max(1e-9, abs(pixel[i] - origin[i]))
        lo, hi = bounds[i]
        for anchor in (lo, (lo+hi)/2, hi):
            span = anchor - pivot[i]
            if abs(span) < .001:
                continue
            for target in targets:
                low, high = target[i]
                for guide in (low, (low+high)/2, high):
                    candidate = (guide - pivot[i]) / span
                    distance = abs((candidate-factor)*span) / size
                    if candidate >= .01 and distance <= tree.smart_snap_distance and (best is None or distance < best[0]):
                        best = distance, candidate, i, guide, target
    if best is None:
        return factor, False
    _, factor, i, guide, target = best
    j = 1-i
    extents = [pivot[j]+(v-pivot[j])*(1 if axis else factor) for v in bounds[j]]
    _canvas_guides[key] = [(i, guide, min(extents[0], target[j][0]), max(extents[1], target[j][1]))]
    return factor, True


def draw_canvas_selection_overlays(shader, region):
    view = region.view2d
    key = region.as_pointer()
    guide_points = []
    for axis, position, low, high in _canvas_guides.get(key, ()):
        points = ((position, low), (position, high)) if axis == 0 else ((low, position), (high, position))
        guide_points.extend(snap_px_half(view.view_to_region(*point, clip=False)) for point in points)
    if guide_points:
        shader.bind()
        shader.uniform_float("color", (0.95, 0.18, 0.65, 1.0))
        batch_for_shader(shader, 'LINES', {"pos": guide_points}).draw(shader)
    if key in _canvas_marquees:
        points = canvas_box_points(canvas_bounds(_canvas_marquees[key]))
        shader.bind()
        gpu.state.line_width_set(1.0)
        shader.uniform_float("color", (0.41, 0.76, 1.0, 0.95))
        batch_for_shader(shader, 'LINE_STRIP', {"pos": points + points[:1]}).draw(shader)


class NODE_OT_armory_canvas_marquee(Operator):
    bl_idname = "node.armory_canvas_marquee"
    bl_label = "Box Select Canvas Elements"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and tree.show_canvas_overlay and context.region.type == 'WINDOW'

    def invoke(self, context, event):
        self.key = context.region.as_pointer()
        self.start = (event.mouse_region_x, event.mouse_region_y)
        self.drag = event.type == 'LEFTMOUSE'
        self.extend = event.shift
        self.subtract = event.ctrl
        self.started = self.drag
        if self.started:
            _canvas_marquees[self.key] = (self.start, self.start)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        point = (event.mouse_region_x, event.mouse_region_y)
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            self.cancel(context)
            return {'CANCELLED'}
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS' and not self.started:
            self.started = True
            self.start = point
            self.extend |= event.shift
            self.subtract |= event.ctrl
        elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self.started:
            self.select(context, point)
            self.cancel(context)
            return {'FINISHED'}
        if self.started:
            _canvas_marquees[self.key] = self.start, point
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def select(self, context, point):
        tree = canvas_shortcut_tree(context)
        with canvas_geometry_scope(tree):
            self.select_in_view(context, point, tree)

    def select_in_view(self, context, point, tree):
        view = context.region.view2d
        selection = canvas_bounds([view.region_to_view(*p) for p in (self.start, point)])
        if not (self.extend or self.subtract):
            activate_canvas_node(tree, None)
        if max(abs(a - b) for a, b in zip(self.start, point)) < 3:
            return
        hits = []
        for node in canvas_paint_order(tree):
            if (not node.is_effectively_visible() or element_selection_locked(node)
                    or canvas_guide_blocks_pointer(node)):
                continue
            bounds = canvas_visible_bounds(tree, node)
            if bounds is None:
                continue
            overlap = canvas_intersect_bounds(selection, bounds)
            if all(low <= high for low, high in overlap):
                quad, _, _ = get_element_corners_view(node, tree)
                if canvas_quad_intersects_box(quad, overlap):
                    node.select = not self.subtract
                    if node.select:
                        reveal_canvas_hierarchy_node(node)
                    hits.append(node)
        active = tree.nodes.active
        if hits and not self.subtract:
            activate_canvas_node(tree, hits[-1], exclusive=False)
        elif active is not None and not active.select:
            selected = canvas_selected_nodes(tree)
            activate_canvas_node(tree, selected[-1] if selected else None, exclusive=False)

    def cancel(self, context):
        _canvas_marquees.pop(self.key, None)
        context.area.tag_redraw()


class NODE_OT_armory_canvas_frame(Operator):
    bl_idname = "node.armory_canvas_frame"
    bl_label = "Frame Canvas"

    selected: BoolProperty(default=False)
    artboards: BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and tree.show_canvas_overlay and context.region is not None

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        if context.region.type != 'WINDOW':
            region = next((item for item in context.area.regions if item.type == 'WINDOW'), None)
            if region is None:
                return {'CANCELLED'}
            with context.temp_override(region=region):
                return self.execute(context)
        bounds = canvas_art_bounds(tree)
        if self.artboards:
            boards, _ = canvas_layer_artboards(tree)
            if not boards:
                self.report({'INFO'}, "Add a canvas layer to show an artboard")
                return {'CANCELLED'}
            (x0, x1), (y0, y1) = bounds
            bounds = canvas_union_bounds([((x0 + dx, x1 + dx), (y0 + dy, y1 + dy))
                                          for _, (dx, dy), _ in boards])
        if self.selected:
            visible = [canvas_visible_bounds(tree, node) for node in canvas_selected_nodes(tree)
                       if node.is_effectively_visible()]
            visible = [box for box in visible if box is not None]
            if not visible:
                return {'PASS_THROUGH'}
            bounds = canvas_union_bounds(visible)
        (xmin, xmax), (ymin, ymax) = bounds
        margin = max(24, (xmax - xmin) * .08, (ymax - ymin) * .08)
        side_width = next((region.width for region in context.area.regions
                           if region.type == 'UI' and region.width > 1), 0)
        width = max(1, context.region.width - side_width)
        ratio = width / max(1, context.region.height)
        half_x = max((xmax - xmin) / 2 + margin, ((ymax - ymin) / 2 + margin) * ratio)
        half_y = half_x / ratio
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        intent_x = cx + half_x * side_width / width
        extent_x = half_x * context.region.width / width
        view = context.region.view2d
        minimum = view.view_to_region(intent_x - extent_x, cy - half_y, clip=False)
        maximum = view.view_to_region(intent_x + extent_x, cy + half_y, clip=False)
        return bpy.ops.view2d.zoom_border(xmin=minimum[0], xmax=maximum[0],
                                          ymin=minimum[1], ymax=maximum[1], zoom_out=False)


CANVAS_ALIGNMENT_ACTIONS = (
    ('LEFT', "Left", 'ALIGN_LEFT'), ('CENTER', "Center", 'ALIGN_CENTER'),
    ('RIGHT', "Right", 'ALIGN_RIGHT'), ('TOP', "Top", 'TRIA_UP'),
    ('MIDDLE', "Middle", 'REMOVE'), ('BOTTOM', "Bottom", 'TRIA_DOWN'),
    ('HORIZONTAL', "Horizontal Distribution", 'ARROW_LEFTRIGHT'),
    ('VERTICAL', "Vertical Distribution", 'SORT_DESC'),
)


class NODE_OT_armory_canvas_align_selection(Operator):
    bl_idname = "node.armory_canvas_align_selection"
    bl_label = "Align or Distribute Selection"
    bl_options = {'REGISTER', 'UNDO'}
    action: EnumProperty(items=[(key, label, label) for key, label, _ in CANVAS_ALIGNMENT_ACTIONS])

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        if tree is None:
            return {'CANCELLED'}
        nodes = canvas_movable_selection(tree)
        boxes = {node: canvas_bounds(get_element_corners_view(node, tree)[0]) for node in nodes}
        distribute = self.action in {'HORIZONTAL', 'VERTICAL'}
        if len(nodes) < (3 if distribute else 2):
            self.report({'WARNING'}, "Select movable elements outside automatic layout")
            return {'CANCELLED'}
        axis = 0 if self.action in {'LEFT', 'CENTER', 'RIGHT', 'HORIZONTAL'} else 1
        bounds = canvas_union_bounds(boxes.values())
        low, high = bounds[axis]
        shifts = {}
        if distribute:
            nodes.sort(key=lambda node: sum(boxes[node][axis]))
            low, high = boxes[nodes[0]][axis][0], boxes[nodes[-1]][axis][1]
            gap = (high - low - sum(boxes[node][axis][1] - boxes[node][axis][0] for node in nodes)) / (len(nodes) - 1)
            cursor = low
            for previous, node in zip(nodes, nodes[1:-1]):
                a, b = boxes[previous][axis]
                cursor += b - a + gap
                shifts[node] = cursor - boxes[node][axis][0]
        else:
            factor = {'LEFT': 0, 'BOTTOM': 0, 'CENTER': .5, 'MIDDLE': .5, 'RIGHT': 1, 'TOP': 1}[self.action]
            target = low + (high - low) * factor
            for node in nodes:
                a, b = boxes[node][axis]
                shifts[node] = target - (a + (b - a) * factor)
        for node, shift in shifts.items():
            if axis == 0:
                node.pos_x += round(shift)
            else:
                node.pos_y -= round(shift)
        context.area.tag_redraw()
        return {'FINISHED'}


_PREFAB_RAW_KEYS = ('width', 'height', '_stretch_mode', '_stretch_width', '_stretch_height',
                    '_armory_canvas_original_element', '_armory_imported_asset_path')
_PREFAB_EXCLUDED = {'responsive_base_width', 'responsive_base_height', 'responsive_edit_layout', 'locked_image_width', 'locked_image_height', 'component_override_text', 'component_override_style', 'layout_mode', 'size_mode_x', 'size_mode_y', 'hierarchy_name', 'hierarchy_selected', 'hierarchy_locked', 'width', 'height', 'z_order', 'stretch_mode', 'asset_image', 'button_image', 'multiline_text',
                    'preview_scroll', 'offset_transform_expanded', 'click_behaviors', 'click_additional_targets',
                    'margin_options_expanded', 'show_child_margin_guide'}


def canvas_prefab_properties():
    return [key for key in ArmoryCanvasNodeBase.__annotations__ if key not in _PREFAB_EXCLUDED]


def canvas_prefab_document(tree):
    stable_ids = ensure_canvas_element_ids(tree, get_ordered_canvas_nodes(tree))
    selected = set(canvas_selected_nodes(tree))
    nodes = [node for node in get_ordered_canvas_nodes(tree)
             if node in selected or any(is_ancestor_of(root, node) for root in selected)]
    indices = {node: index for index, node in enumerate(nodes)}
    entries = []
    if not nodes:
        return {'version': 1, 'elements': entries}
    roots = [node for node in nodes if get_parent_node(node) not in indices]
    locations = {node: node.get_world_pos(tree) for node in roots}
    origin_x = min(location[0] for location in locations.values())
    origin_y = min(location[1] for location in locations.values())
    for node in nodes:
        props = {}
        for key in canvas_prefab_properties():
            value = getattr(node, key)
            props[key] = list(value) if getattr(node.bl_rna.properties[key], 'is_array', False) else value
        if props['asset_path'] and props['asset_type'] != 'NONE':
            props['asset_path'] = os.path.abspath(bpy.path.abspath(props['asset_path']))
        if props['button_image_path']:
            props['button_image_path'] = os.path.abspath(bpy.path.abspath(props['button_image_path']))
        parent = indices.get(get_parent_node(node))
        if parent is None:
            x, y = locations[node]
            props.update(anchor='0', pos_x=x - origin_x, pos_y=y - origin_y)
        raw = {key: node[key] for key in _PREFAB_RAW_KEYS if key in node}
        target_index = indices.get(tree.nodes.get(node.click_target))
        props.pop('click_target', None)
        show_target_index = indices.get(tree.nodes.get(node.click_show_target))
        props.pop('click_show_target', None)
        additional = canvas_click_target_ids(tree, indices, (entry.target for entry in node.click_additional_targets))
        behaviors = []
        for behavior in node.click_behaviors:
            targets = canvas_click_target_ids(tree, indices, (behavior.target, *(entry.target for entry in behavior.additional_targets)))
            if targets:
                behaviors.append(dict(action=behavior.action, target=targets[0], additional_targets=targets[1:],
                                      title=behavior.title, message=behavior.message, event=behavior.event))
        entries.append({'node': node.bl_idname, 'source_id': stable_ids[node], 'parent': parent, 'properties': props, 'raw': raw,
                        'click_target_index': target_index, 'click_additional_targets': additional,
                        'click_show_target_index': show_target_index, 'click_behaviors': behaviors})
    return {'version': 1, 'elements': entries}


def canvas_component_entries(entries):
    if not isinstance(entries, list) or not entries:
        raise ValueError("The linked prefab has no elements")
    found = {}
    for entry in entries:
        source_id = entry.get('source_id') if isinstance(entry, dict) else None
        if type(source_id) is not int or source_id < 0 or source_id in found:
            raise ValueError("Save this prefab with version 092 to add component IDs")
        found[source_id] = entry
    return found


def place_canvas_prefab(tree, document, linked_path=""):
    if not isinstance(document, dict) or document.get('version') != 1 or not isinstance(document.get('elements'), list):
        raise ValueError("Unsupported Canvas prefab")
    entries = document['elements']
    node_types = set(TYPE_TO_NODE_BL_IDNAME.values())
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.get('node') not in node_types or not all(
                isinstance(entry.get(key), dict) for key in ('properties', 'raw')):
            raise ValueError("Invalid prefab element")
        seen = {index}
        parent = entry.get('parent')
        while parent is not None:
            if type(parent) is not int or not 0 <= parent < len(entries) or parent in seen:
                raise ValueError("Invalid prefab hierarchy")
            seen.add(parent)
            ancestor = entries[parent]
            if not isinstance(ancestor, dict):
                raise ValueError("Invalid prefab hierarchy")
            parent = ancestor.get('parent')
    if not entries:
        raise ValueError("The prefab has no elements")
    if linked_path:
        canvas_component_entries(entries)
        component_source = canvas_blend_path(linked_path)
    prior_dirty = tree.is_dirty
    prior_active = tree.nodes.active
    prior_selection = [node for node in tree.nodes if node.select]
    nodes = []
    next_order = max((node.z_order for node in get_ordered_canvas_nodes(tree)), default=-1) + 1
    fields = set(canvas_prefab_properties())
    try:
        for index, entry in enumerate(entries):
            node = tree.nodes.new(entry['node'])
            nodes.append(node)
            node.z_order = next_order + index
            set_canvas_node_box_location(node, (canvas_preview_size(tree)[0] + 120 + (index % 3) * 200,
                                                canvas_view_top(tree) - (index // 3) * 90))
            for key, value in entry['properties'].items():
                if key in fields and key != 'asset_name':
                    setattr(node, key, value)
            if 'asset_name' in entry['properties']:
                node.asset_name = entry['properties']['asset_name']
        targets = dict(enumerate(nodes))
        for index, entry in enumerate(entries):
            node = nodes[index]
            restore_canvas_additional_targets(node.click_additional_targets, entry.get('click_additional_targets'), targets)
            target_index = entry.get('click_target_index')
            if type(target_index) is int and 0 <= target_index < len(nodes):
                node.click_target = nodes[target_index].name
            show_index = entry.get('click_show_target_index')
            if type(show_index) is int and 0 <= show_index < len(nodes):
                node.click_show_target = nodes[show_index].name
            if node.click_action != 'NONE' or node.click_show_target:
                migrate_canvas_click_behaviors(node)
            extras = entry.get('click_behaviors')
            if isinstance(extras, list):
                restore_canvas_click_behaviors(node, extras, targets)
            parent = entry.get('parent')
            if parent is not None:
                if not set_node_parent(tree, node, nodes[parent]):
                    raise ValueError("Unable to restore prefab hierarchy")
            else:
                node.pos_x += 24
                node.pos_y += 24
            for key, value in entry['raw'].items():
                if key in _PREFAB_RAW_KEYS:
                    node[key] = value
    except (RuntimeError, TypeError, ValueError, OverflowError):
        for node in reversed(nodes):
            tree.nodes.remove(node)
        for node in tree.nodes:
            node.select = node in prior_selection
        tree.nodes.active = prior_active
        tree.is_dirty = prior_dirty
        raise
    if linked_path:
        from uuid import uuid4
        instance = uuid4().hex
        for node, entry in zip(nodes, entries):
            node['_component_source'] = component_source
            parent_index = entry.get('parent')
            node['_component_source_parent'] = -1 if parent_index is None else entries[parent_index]['source_id']
            node['_component_instance'] = instance
            node['_component_element'] = entry['source_id']
    roots = [node for node, entry in zip(nodes, entries) if entry.get('parent') is None]
    activate_canvas_node(tree, roots[0])
    for node in roots:
        node.select = True
    tree.is_dirty = True
    return len(nodes)


_canvas_simulations = {}


def simulation_value(node, key, default):
    session = _canvas_simulations.get(node.id_data.as_pointer())
    if session is None:
        return default
    return session['values'].get((node.name, key), default)


def canvas_slider_number(node, ratio):
    minimum = node.slider_minimum
    span = max(0.000001, node.slider_maximum - minimum)
    offset = max(0, min(1, ratio)) * span
    if node.slider_step and 0 < ratio < 1:
        offset = round(offset / node.slider_step) * node.slider_step
    return minimum + min(span, offset)


def canvas_slider_fraction(node, value):
    return max(0, min(1, (value - node.slider_minimum) /
                      max(.000001, node.slider_maximum - node.slider_minimum)))


def canvas_tab_group_for(node, tab):
    if (tab == node or not isinstance(tab, ArmoryCanvasNodeBase)
            or tab.armory_type != '2' or tab.header_behavior != 'TAB'
            or is_ancestor_of(node, tab)):
        return None
    group = get_parent_node(tab)
    return group if group and group.armory_type == '3' and group.tab_group else None


def canvas_content_tab(node):
    tab = node.id_data.nodes.get(node.visible_with_tab)
    return tab if canvas_tab_group_for(node, tab) else None


_TAB_SELECTOR_STRINGS = {}


def canvas_content_tab_group(node):
    tab = canvas_content_tab(node)
    if tab is not None:
        return get_parent_node(tab)
    group = node.id_data.nodes.get(node.content_tab_group_name)
    if (isinstance(group, ArmoryCanvasNodeBase) and group.armory_type == '3'
            and group.tab_group and group != node and not is_ancestor_of(node, group)):
        return group
    return None


def canvas_tab_group_selector_items(node, context):
    options = [('NONE', "None", "No Tab Group", 0)]
    nodes = node.id_data.nodes
    for index, group in enumerate(nodes, 1):
        if (isinstance(group, ArmoryCanvasNodeBase) and group.armory_type == '3'
                and group.tab_group and group != node and not is_ancestor_of(node, group)):
            label = group.element_name or group.name
            options.append((*(_TAB_SELECTOR_STRINGS.setdefault(value, value)
                              for value in (group.name, label, "Tab Group")), index))
    return options


def canvas_tab_group_selector_get(node):
    group = canvas_content_tab_group(node)
    return node.id_data.nodes.find(group.name) + 1 if group is not None else 0


def canvas_tab_group_selector_set(node, value):
    nodes = node.id_data.nodes
    group = nodes[value - 1] if 0 < value <= len(nodes) else None
    if group != canvas_content_tab_group(node):
        node.visible_with_tab = ""
    node.content_tab_group_name = group.name if group is not None else ""


def canvas_tab_selector_items(node, context):
    options = [('NONE', "None", "Always visible", 0)]
    group = canvas_content_tab_group(node)
    if group is not None:
        for index, tab in enumerate(node.id_data.nodes, 1):
            if canvas_tab_group_for(node, tab) == group:
                label = tab.element_name or tab.name
                options.append((*(_TAB_SELECTOR_STRINGS.setdefault(value, value)
                                  for value in (tab.name, label, "Tab in this group")), index))
    return options


def canvas_tab_selector_get(node):
    if canvas_content_tab(node) is None:
        return 0
    return node.id_data.nodes.find(node.visible_with_tab) + 1


def canvas_tab_selector_set(node, value):
    nodes = node.id_data.nodes
    tab = nodes[value - 1] if 0 < value <= len(nodes) else None
    group = canvas_content_tab_group(node)
    node.visible_with_tab = tab.name if group is not None and canvas_tab_group_for(node, tab) == group else ""
    node.content_tab_group_name = group.name if group is not None else ""



def canvas_preview_node_visible(node):
    if node.id_data.as_pointer() in _canvas_simulations and node.guide_layer and canvas_is_layer(node):
        return False
    return simulation_value(node, 'visible', node.visible) and not simulation_value(
        node, 'closed', False) and canvas_tab_content_visible(node)


def canvas_click_target_ids(tree, ids, names):
    return list(dict.fromkeys(ids[target] for name in names if (target := tree.nodes.get(name)) in ids))


def restore_canvas_additional_targets(collection, ids, nodes):
    if isinstance(ids, list):
        for target_id in ids:
            if type(target_id) is int and target_id in nodes:
                collection.add().target = nodes[target_id].name


def restore_canvas_click_behaviors(node, rules, targets):
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        target_id, action = rule.get('target'), rule.get('action')
        if type(target_id) is not int or target_id not in targets or action not in {item[0] for item in CANVAS_CLICK_ACTIONS}:
            continue
        behavior = node.click_behaviors.add()
        behavior.action, behavior.target = action, targets[target_id].name
        restore_canvas_additional_targets(behavior.additional_targets, rule.get('additional_targets'), targets)
        for prop in ("title", "message", "event"):
            value = rule.get(prop)
            if isinstance(value, str):
                setattr(behavior, prop, value)


def canvas_click_behavior_groups(source):
    names = (source.click_target, *(entry.target for entry in source.click_additional_targets))
    yield source.click_action, names, (source.dialog_title, source.dialog_message, source.dialog_event)
    if source.click_action == 'HIDE' and source.click_show_target and source.click_show_target not in names:
        yield 'SHOW', (source.click_show_target,), ("", "", "")
    for behavior in source.click_behaviors:
        names = (behavior.target, *(entry.target for entry in behavior.additional_targets))
        yield behavior.action, names, (behavior.title, behavior.message, behavior.event)


def canvas_click_rules(source):
    for action, names, dialog in canvas_click_behavior_groups(source):
        for name in dict.fromkeys(names):
            if name:
                yield action, name, dialog


def canvas_apply_click_rule(tree, state, source):
    if canvas_guide_layer(source) is not None:
        return
    values = state['values']
    changed = False
    for action, target_name, dialog in canvas_click_rules(source):
        target = tree.nodes.get(target_name)
        if (action == 'NONE' or not isinstance(target, ArmoryCanvasNodeBase)
                or canvas_guide_layer(target) is not None):
            continue
        key = (target.name, 'visible')
        if action == 'TOGGLE':
            values[key] = not values.get(key, target.visible)
        else:
            values[key] = action in {'SHOW', 'OPEN_DIALOG'}
        if values[key]:
            values[target.name, 'closed'] = False
        if action == 'OPEN_DIALOG':
            values[target.name, 'dialog'] = dialog
        elif action == 'CONFIRM':
            payload = values.get((target.name, 'dialog'))
            if payload and payload[2]:
                state['event'] = payload[2]
        changed = True
    if changed:
        state.pop('hit_index', None)
        invalidate_canvas_geometry(tree)


def canvas_activate_preview_tab(tree, state, group, tab):
    values = state['values']
    values[group.name, 'tab'] = tab.name
    for node in tree.nodes:
        if isinstance(node, ArmoryCanvasNodeBase) and canvas_content_tab(node) == tab:
            values[node.name, 'visible'] = True
            values[node.name, 'closed'] = False
    state.pop('hit_index', None)
    invalidate_canvas_geometry(tree)


def canvas_tab_content_visible(node):
    if node.id_data.as_pointer() not in _canvas_simulations:
        return True
    tab = canvas_content_tab(node)
    return tab is None or canvas_guide_layer(tab) is not None or canvas_header_selected(tab)


def canvas_active_tab(group):
    tabs = [node for node in get_direct_children(group.id_data, group)
            if node.visible and node.armory_type == '2' and node.header_behavior == 'TAB']
    initial = tabs[min(group.tab_initial_index, len(tabs) - 1)].name if tabs else ''
    return simulation_value(group, 'tab', initial)


def canvas_header_selected(node):
    group = get_parent_node(node)
    return bool(group and group.armory_type == '3' and group.tab_group
                and node.header_behavior == 'TAB' and canvas_active_tab(group) == node.name)


def canvas_progress_accepts_pointer(node):
    return node.armory_type in {'9', '19'} and node.interactible


def canvas_circular_progress_fraction(u, v):
    x, y = u - .5, v - .5
    if math.hypot(x, y) < .03:
        return None
    return (math.atan2(x, y) / math.tau) % 1.0


def canvas_pointer_handles(node):
    if node.disabled or node.mouse_filter == 'IGNORE' or canvas_is_layer(node):
        return False
    if node.armory_type in {'9', '19'}:
        return canvas_progress_accepts_pointer(node)
    return bool(node.click_action != 'NONE' or node.click_behaviors or node.event_name
                or node.armory_type in {'2', '6', '7', '8', '10', '11', '20'})


def canvas_navigation_control(node):
    return int(node.armory_type) in {2, 6, 7} and node.control_variant != 'STEPPER'


def canvas_navigation_choice(candidates, current, command):
    """Candidate order is stable. Positions are in screen coordinates with Y down."""
    names = [entry[0] for entry in candidates]
    if not names:
        return ''
    if current not in names:
        return next((name for name, _, _, default in candidates if default), names[0])
    index = names.index(current)
    if command in {'next', 'previous'}:
        return names[(index + (1 if command == 'next' else -1)) % len(names)]
    direction = {'left': (-1, 0), 'right': (1, 0), 'up': (0, -1), 'down': (0, 1)}.get(command)
    if direction is None:
        return current
    _, x, y, _ = candidates[index]
    choices = []
    dx, dy = direction
    for order, (name, cx, cy, _) in enumerate(candidates):
        forward = (cx - x) * dx + (cy - y) * dy
        if forward > 0:
            side = (cx - x) * dy - (cy - y) * dx
            choices.append((forward + 2 * abs(side), order, name))
    return min(choices)[2] if choices else current


def canvas_preview_navigation(tree, state, command=None):
    ordered = canvas_preview_order(tree, canvas_paint_order(tree))
    modal = canvas_preview_modal(tree)
    scope = modal.name if modal else ''
    focus = state.get('nav_focus', '')
    if scope != state.get('nav_modal', ''):
        previous = state.get('nav_modal', '')
        history = state.setdefault('nav_history', {})
        history[previous] = focus
        focus = history.get(scope, '')
        state['nav_modal'] = scope
    if command == 'back' and modal is not None:
        state['values'][modal.name, 'visible'] = False
        state['values'][modal.name, 'closed'] = True
        if modal.navigation_cancel_event:
            state['event'] = modal.navigation_cancel_event
        invalidate_canvas_geometry(tree)
        return canvas_preview_navigation(tree, state)
    candidates = []
    for node in ordered:
        if (not canvas_navigation_control(node) or node.disabled or node.navigation_skip
                or not node.is_effectively_visible() or (modal and not is_ancestor_of(modal, node))):
            continue
        bounds = canvas_visible_bounds(tree, node, interaction=True)
        if bounds is not None:
            (left, right), (bottom, top) = bounds
            candidates.append((node.name, (left + right) / 2, -(bottom + top) / 2, node.navigation_default))
    candidates.sort(key=lambda entry: (entry[2], entry[1], entry[0]))
    previous_focus = tree.nodes.get(state.get('nav_focus', ''))
    state['nav_focus'] = canvas_navigation_choice(candidates, focus, command)
    selected = tree.nodes.get(state['nav_focus'])
    if previous_focus != selected:
        for node, key in ((previous_focus, 'navigation_blur_event'), (selected, 'navigation_focus_event')):
            if node is not None and getattr(node, key):
                state['event'] = getattr(node, key)
    return selected


def canvas_pointer_route(hits):
    reachable = []
    handled = None
    for node in hits:
        if node.mouse_filter == 'IGNORE':
            continue
        reachable.append(node)
        if handled is None:
            if canvas_pointer_handles(node):
                handled = node
            elif node.mouse_filter == 'PASS':
                parent = get_parent_node(node)
                while parent is not None:
                    if canvas_pointer_handles(parent):
                        handled = parent
                        break
                    if parent.mouse_filter == 'STOP':
                        break
                    parent = get_parent_node(parent)
        if node.mouse_filter == 'STOP':
            break
    return reachable, handled


def simulation_hits(tree, state, point):
    global _canvas_draw_cache
    previous = _canvas_draw_cache
    _canvas_draw_cache = canvas_geometry_cache(tree)
    try:
        if 'hit_index' not in state:
            cells, large = {}, []
            for rank, node in enumerate(canvas_preview_order(tree, canvas_paint_order(tree))):
                if canvas_is_layer(node) or node.mouse_filter == 'IGNORE':
                    continue
                if not (node.mouse_filter == 'STOP' or (node.mouse_filter == 'PASS' and get_parent_node(node) is not None)
                        or node.event_name or (node.click_action != 'NONE' or node.click_behaviors)
                        or node.tooltip_text or node.tooltip_image or canvas_scroll_enabled(node)
                        or (node.armory_type == '3' and node.container_ui != 'DEFAULT' and not canvas_is_layer(node))
                        or canvas_progress_accepts_pointer(node)
                        or int(node.armory_type) in {1,2,6,7,8,10,11,20}):
                    continue
                if not node.is_effectively_visible():
                    continue
                bounds = canvas_visible_bounds(tree, node, interaction=True)
                if bounds is None:
                    continue
                (x0,x1),(y0,y1) = [(math.floor(lo/128),math.floor(hi/128)) for lo,hi in bounds]
                entry = (rank, node)
                if (x1-x0+1)*(y1-y0+1) > 64:
                    large.append(entry)
                else:
                    for x in range(x0,x1+1):
                        for y in range(y0,y1+1):
                            cells.setdefault((x,y), []).append(entry)
            state['hit_index'] = cells, large
        cells, large = state['hit_index']
        local = cells.get(tuple(math.floor(v/128) for v in point), ())
        candidates = reversed(sorted((*local, *large))) if large else reversed(local)
        return [node for _,node in candidates if canvas_point_in_visible_node(tree, node, point, interaction=True)]
    finally:
        _canvas_draw_cache = previous


def simulation_uv(tree, node, point):
    corners = canvas_interaction_corners(tree, node)
    offset = Vector(point) - Vector(corners[0])
    axes = [Vector(corners[i]) - Vector(corners[0]) for i in (1, 3)]
    return tuple(offset.dot(axis) / max(.000001, axis.length_squared) for axis in axes)


def split_canvas_combo_options(text):
    return [item.strip() for item in re.split(r'-(?:[ \t]+|(?=\d))|;|\n', normalize_text_lines(text)) if item.strip()]


def canvas_combo_content(node):
    title = node.text_content
    options = node.preview_combo_items
    if not node.is_property_set('preview_combo_items'):
        legacy_title, separator, legacy_options = title.partition('/- ')
        if separator:
            title, options = legacy_title, legacy_options
    items = split_canvas_combo_options(options)
    return title.strip(), items or [node.element_name]


def simulation_options(node):
    return canvas_combo_content(node)[1]


class NODE_OT_armory_canvas_simulate(Operator):
    bl_idname = "node.armory_canvas_simulate"
    bl_label = "Preview"
    bl_description = "Interact with this canvas in Blender. Click again or press Escape to stop"

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        if tree is None:
            return {'CANCELLED'}
        self.key = tree.as_pointer()
        previous = _canvas_simulations.pop(self.key, None)
        invalidate_canvas_geometry(tree)
        if previous is not None:
            sync_canvas_node_visibility(tree)
            context.area.tag_redraw()
            return {'FINISHED'}
        self.tree = tree
        self.area = context.area
        self.region = next(r for r in self.area.regions if r.type == 'WINDOW')
        self.state = {'values': {}, 'hover': '', 'pressed': '', 'event': '',
                      'resolution': canvas_oriented_size(tree),
                      'resolution_rotated': tree.canvas_resolution_rotated,
                      'preset_index': tree.canvas_quick_preset_index}
        _canvas_simulations[self.key] = self.state
        if tree.menu_navigation:
            self.state['nav_active'] = True
            canvas_preview_navigation(tree, self.state)
        sync_canvas_node_visibility(tree)
        self.focus = self.combo = self.slider = self.bar = self.window_drag = self.split_drag = self.pending_drag = None
        tree.show_canvas_overlay = True
        with context.temp_override(region=self.region):
            bpy.ops.node.armory_canvas_frame()
        self.area.tag_redraw()
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def stop(self):
        if _canvas_simulations.get(self.key) is self.state:
            _canvas_simulations.pop(self.key, None)
            sync_canvas_node_visibility(self.tree)
            invalidate_canvas_geometry(self.tree)
        self.area.tag_redraw()
        return {'FINISHED'}

    def activate(self, hit, side=0):
        values, nodes = self.state['values'], self.tree.nodes
        kind = int(hit.armory_type)
        self.state['event'] = hit.event_name
        canvas_apply_click_rule(self.tree, self.state, hit)
        parent = get_parent_node(hit)
        if parent and parent.armory_type == '3' and parent.container_ui == 'LIST':
            values[parent.name, 'list_row'] = hit.name
            self.state['list_focus'] = parent.name
        popup = parent
        while popup is not None and not popup.popup_menu:
            popup = get_parent_node(popup)
        if popup is not None and kind == 2:
            values[popup.name, 'expanded'] = False
            self.state.pop('hit_index', None)
        if kind == 2 and (hit.popup_menu or hit.header_behavior == 'PANEL'):
            expanded = not simulation_value(hit, 'expanded', hit.panel_open)
            values[hit.name, 'expanded'] = expanded
            if hit.popup_menu:
                stack = self.state.setdefault('window_stack', [])
                if hit.name in stack:
                    stack.remove(hit.name)
                if expanded:
                    stack.append(hit.name)
            self.state.pop('hit_index', None)
        elif kind == 2 and hit.header_behavior == 'TAB':
            group = get_parent_node(hit)
            if group and group.armory_type == '3' and group.tab_group:
                canvas_activate_preview_tab(self.tree, self.state, group, hit)
        elif kind == 6:
            switch = hit.control_variant == 'SWITCH'
            key = 'switch' if switch else 'checked'
            values[hit.name,key] = not simulation_value(hit,key,hit.switch_initial if switch else hit.preview_checked)
        elif kind == 7:
            for n in nodes:
                if isinstance(n,ArmoryCanvasNodeBase) and n.armory_type == '7' and get_parent_node(n)==get_parent_node(hit):
                    values[n.name,'radio'] = n==hit
        elif kind == 8:
            self.combo = hit.name
            values[hit.name,'open'] = True
        elif kind in {10,11,20}:
            self.focus = hit.name
            values[hit.name, 'focus'] = True
        elif kind == 2 and hit.control_variant == 'STEPPER':
            direction = side if side == self.state.get('pressed_end') else 0
            values[hit.name,'step'] = max(hit.step_min,min(max(hit.step_min,hit.step_max),canvas_step_value(hit)+direction*hit.step_amount))

    def modal(self, context, event):
        if _canvas_simulations.get(self.key) is not self.state:
            return {'FINISHED'}
        if self.area.type != 'NODE_EDITOR' or self.area.spaces.active.edit_tree != self.tree:
            return self.stop()
        if event.type == 'WINDOW_DEACTIVATE':
            return self.stop()
        if event.value == 'PRESS' and self.tree.menu_navigation and not self.focus and not self.combo:
            command = {'TAB': 'previous' if event.shift else 'next', 'LEFT_ARROW': 'left', 'RIGHT_ARROW': 'right',
                       'UP_ARROW': 'up', 'DOWN_ARROW': 'down', 'RET': 'activate', 'NUMPAD_ENTER': 'activate',
                       'SPACE': 'activate', 'ESC': 'back'}.get(event.type)
            if command is not None and (command != 'back' or self.state.get('nav_modal')):
                self.state['nav_active'] = True
                hit = canvas_preview_navigation(self.tree, self.state, command)
                if command == 'activate' and hit is not None:
                    self.activate(hit)
                    canvas_preview_navigation(self.tree, self.state)
                self.region.tag_redraw()
                return {'RUNNING_MODAL'}
        if event.type == 'ESC' and event.value == 'PRESS':
            return self.stop()
        if self.state.pop('resolution_changed', False):
            self.slider = self.bar = self.window_drag = self.split_drag = self.pending_drag = None
        region = self.region
        x, y = event.mouse_x - region.x, event.mouse_y - region.y
        if not (0 <= x < region.width and 0 <= y < region.height) and not (self.bar or self.slider or self.window_drag or self.split_drag or self.pending_drag):
            if self.state['hover']:
                self.state['hover'] = ''
                self.state['hover_end'] = 0
                self.state['tooltip'] = ''
                region.tag_redraw()
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                self.state['pressed'] = ''
            return {'PASS_THROUGH'}
        point = region.view2d.region_to_view(x, y)
        values = self.state['values']
        nodes = self.tree.nodes
        if self.pending_drag:
            name, start, offset, press_pixel = self.pending_drag
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                self.pending_drag = None
            elif event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'} and math.hypot(
                    x - press_pixel[0], y - press_pixel[1]) >= 4:
                self.window_drag = (name, start, offset)
                self.pending_drag = None
                self.state['pressed'] = ''
                self.state['hover'] = ''
                self.state['tooltip'] = ''
        if self.window_drag or self.split_drag:
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                self.window_drag = self.split_drag = None
            elif event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
                if self.window_drag:
                    name, start, offset = self.window_drag
                    values[name, 'window_offset'] = (offset[0] + point[0] - start[0], offset[1] - point[1] + start[1])
                else:
                    pane = nodes.get(self.split_drag)
                    if pane:
                        u, _ = simulation_uv(self.tree, pane, point)
                        left, _, right, _ = pane.layout_padding
                        usable = max(1, pane.width - left - right - pane.radio_spacing)
                        fraction = (u * pane.width - left - pane.radio_spacing / 2) / usable
                        values[pane.name, 'split'] = max(.1, min(.9, fraction))
                invalidate_canvas_geometry(self.tree)
                region.tag_redraw()
            return {'RUNNING_MODAL'}
        if self.combo and nodes.get(self.combo):
            combo = nodes[self.combo]
            u, v = simulation_uv(self.tree, combo, point)
            index = math.floor(-v)
            highlight = index if 0 <= u <= 1 and 0 <= index < min(24, len(simulation_options(combo))) else -1
            if values.get((combo.name, 'combo_hover')) != highlight:
                values[combo.name, 'combo_hover'] = highlight
                region.tag_redraw()
        previous_event = self.state['event']
        focus = nodes.get(self.focus or '')
        if focus and event.value == 'PRESS' and event.type not in {'LEFTMOUSE', 'RIGHTMOUSE', 'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            key = (focus.name, 'input')
            value = values.get(key, focus.preview_input_text or focus.text_content)
            if focus.armory_type == '11':
                values[key] = event.type
                values[focus.name, 'focus'] = False
                self.focus = None
            elif event.type == 'BACK_SPACE':
                values[key] = value[:-1]
            elif event.type in {'RET', 'NUMPAD_ENTER'}:
                if focus.armory_type == '20':
                    values[key] = value + '\n'
                else:
                    values[focus.name, 'focus'] = False
                    self.focus = None
            elif event.unicode and event.unicode.isprintable():
                values[key] = value + event.unicode
            self.state['event'] = focus.event_name
            if previous_event != focus.event_name:
                self.area.tag_redraw()
            else:
                region.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.value == 'PRESS' and event.type in {'UP_ARROW', 'DOWN_ARROW', 'RET', 'NUMPAD_ENTER'}:
            list_node = nodes.get(self.state.get('list_focus', ''))
            if list_node and list_node.is_effectively_visible() and not self.focus:
                rows = [row for row in get_direct_children(self.tree, list_node)
                        if row.armory_type == '2' and row.is_effectively_visible() and not row.disabled]
                if rows:
                    selected = values.get((list_node.name, 'list_row'))
                    index = next((i for i, row in enumerate(rows) if row.name == selected), -1)
                    if event.type in {'RET', 'NUMPAD_ENTER'}:
                        if index >= 0:
                            self.state['event'] = rows[index].event_name
                    else:
                        direction = -1 if event.type == 'UP_ARROW' else 1
                        index = max(0, min(len(rows) - 1, index + direction))
                        values[list_node.name, 'list_row'] = rows[index].name
                        y = rows[index].get_world_pos(self.tree)[1] - list_node.get_world_pos(self.tree)[1]
                        offsets = list(canvas_scroll_offset(list_node))
                        offsets[1] += min(y, 0) + max(0, y + rows[index].height - list_node.height)
                        values[list_node.name, 'scroll'] = offsets
                        invalidate_canvas_geometry(self.tree)
                    region.tag_redraw()
                    return {'RUNNING_MODAL'}
        if event.type not in {'LEFTMOUSE', 'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            return {'RUNNING_MODAL'}
        previous_hover = self.state['hover'], self.state.get('hover_end', 0), self.state.get('tooltip')
        hits = simulation_hits(self.tree, self.state, point)
        modal = canvas_preview_modal(self.tree)
        if modal:
            hits = [node for node in hits if node == modal or is_ancestor_of(modal, node)]
        hits, hit = canvas_pointer_route(hits)
        scrollers = ([node for node in hits if canvas_scroll_enabled(node)]
                     if event.type in {'LEFTMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'} else ())
        self.state['hover'] = hit.name if hit else ''
        hovered = hits[0] if hits else None
        self.state['tooltip'] = hovered.name if hovered and (hovered.tooltip_text or hovered.tooltip_image) else ''
        side = 0
        if hit and hit.control_variant == 'STEPPER':
            u, _ = simulation_uv(self.tree, hit, point)
            edge = min(hit.height / max(1, hit.width), 1/3)
            side = -1 if u <= edge else 1 if u >= 1-edge else 0
        self.state['hover_end'] = side
        if (event.type in {'MOUSEMOVE','INBETWEEN_MOUSEMOVE'} and not (self.bar or self.slider)
                and previous_hover == (self.state['hover'], side, self.state['tooltip'])):
            return {'RUNNING_MODAL'}
        if event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'}:
            for node in scrollers:
                limits = canvas_scroll_range(node)
                axis = 0 if event.shift or not limits[1] else 1
                old = list(canvas_scroll_offset(node))
                value = min(limits[axis], max(0, old[axis] + (40 if event.type == 'WHEELDOWNMOUSE' else -40)))
                if value != old[axis]:
                    old[axis] = value
                    values[node.name, 'scroll'] = old
                    invalidate_canvas_geometry(self.tree)
                    break
        elif event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            self.state.pop('list_focus', None)
            if hits:
                window = hits[0]
                while window and not (window.armory_type == '3' and window.container_ui in {'WINDOW', 'MODAL'}):
                    window = get_parent_node(window)
                if window:
                    stack = self.state.setdefault('window_stack', [])
                    if window.name in stack:
                        stack.remove(window.name)
                    stack.append(window.name)
                    invalidate_canvas_geometry(self.tree)
                    u, v = simulation_uv(self.tree, window, point)
                    title = canvas_window_title_height(window)
                    if 0 <= u <= 1 and 1 - title / window.height <= v <= 1:
                        distance = (1-u)*window.width
                        if distance <= title:
                            values[window.name, 'closed'] = True
                        elif window.container_ui == 'WINDOW' and distance <= 2*title:
                            values[window.name, 'maximized'] = not simulation_value(window, 'maximized', False)
                        elif (window.container_ui == 'WINDOW' and window.preview_drag_enabled
                              and not simulation_value(window, 'maximized', False)):
                            self.window_drag = (window.name, point, simulation_value(window, 'window_offset', (0, 0)))
                        invalidate_canvas_geometry(self.tree)
                        region.tag_redraw()
                        return {'RUNNING_MODAL'}
                split = next((node for node in hits if node.armory_type == '3' and node.container_ui == 'SPLIT'), None)
                if split:
                    fraction = canvas_split_fraction(split)
                    if fraction is not None:
                        u, _ = simulation_uv(self.tree, split, point)
                        left, _, right, _ = split.layout_padding
                        divider = left + (split.width - left - right - split.radio_spacing) * fraction + split.radio_spacing / 2
                        if abs(u * split.width - divider) <= 8:
                            self.split_drag = split.name
                            return {'RUNNING_MODAL'}
            for popup in nodes:
                if (isinstance(popup, ArmoryCanvasNodeBase) and popup.popup_menu
                        and simulation_value(popup, 'expanded', popup.panel_open)
                        and not any(item == popup or is_ancestor_of(popup, item) for item in hits)):
                    values[popup.name, 'expanded'] = False
                    self.state.pop('hit_index', None)
            if self.focus:
                values[self.focus, 'focus'] = False
            self.focus = None
            for node in scrollers:
                for axis, track, thumb, travel, limit in canvas_scroll_bars(self.tree, node):
                    if travel and all(lo <= point[i] <= hi for i,(lo,hi) in enumerate(track)):
                        self.bar = (node.name, axis, sum(thumb[axis])/2 if not thumb[axis][0] <= point[axis] <= thumb[axis][1] else point[axis],
                                    canvas_scroll_offset(node)[axis], limit/travel*(1 if axis==0 else -1), limit)
                        break
                if self.bar:
                    break
            if self.combo:
                combo = nodes.get(self.combo)
                self.combo = None
                if combo:
                    u,v = simulation_uv(self.tree, combo, point)
                    index = math.floor(-v)
                    clip = canvas_scroll_clip(self.tree, combo)
                    if (0 <= u <= 1 and v < 0 and 0 <= index < min(24,len(simulation_options(combo)))
                            and (clip is None or all(lo <= point[i] <= hi for i,(lo,hi) in enumerate(clip)))):
                        values[combo.name,'index'] = index
                        self.state['event'] = combo.event_name
                        hit = None
                    values[combo.name,'open'] = False
            self.state['pressed_end'] = side
            self.state['pressed'] = hit.name if hit and not self.bar else ''
            drag_target = None
            if not self.bar:
                if (hit and hit.armory_type == '2' and hit.preview_drag_enabled
                        and (hit.popup_menu or hit.header_behavior == 'TAB')):
                    drag_target = hit
                elif not hit or not canvas_progress_accepts_pointer(hit):
                    container = hovered
                    while container is not None:
                        if (container.armory_type == '3' and container.container_ui == 'LIST'
                                and container.preview_drag_enabled):
                            drag_target = container
                            break
                        container = get_parent_node(container)
            if drag_target is not None:
                offset = simulation_value(drag_target, 'window_offset', (0, 0))
                self.pending_drag = (drag_target.name, point, offset, (x, y))
            if hit and canvas_progress_accepts_pointer(hit) and not self.bar:
                self.slider = hit.name
        if self.bar:
            name,axis,start,offset,factor,limit = self.bar
            node = nodes.get(name)
            if node:
                offsets = list(canvas_scroll_offset(node))
                offsets[axis] = max(0,min(limit,offset+(point[axis]-start)*factor))
                if offsets != list(canvas_scroll_offset(node)):
                    values[name,'scroll'] = offsets
                    invalidate_canvas_geometry(self.tree)
        if self.slider and nodes.get(self.slider):
            node = nodes[self.slider]
            if canvas_progress_accepts_pointer(node):
                u, v = simulation_uv(self.tree, node, point)
                if node.armory_type == '19':
                    ratio = canvas_circular_progress_fraction(u, v)
                    if ratio is not None:
                        values[node.name, 'progress'] = round(ratio * node.progress_total)
                else:
                    values[node.name, 'slider'] = min(1, max(0, u))
                self.state['event'] = node.event_name
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if hit and self.state['pressed'] == hit.name:
                if self.tree.menu_navigation and canvas_navigation_control(hit) and not hit.navigation_skip:
                    self.state['nav_focus'] = hit.name
                self.activate(hit, side)
                if self.tree.menu_navigation:
                    canvas_preview_navigation(self.tree, self.state)
            self.slider = self.bar = None
            self.state['pressed'] = ''
        if previous_event != self.state['event']:
            self.area.tag_redraw()
        else:
            region.tag_redraw()
        return {'RUNNING_MODAL'}


def draw_canvas_alignment(layout, tree):
    count = len(canvas_movable_selection(tree))
    for first, last in ((0, 3), (3, 6)):
        row = layout.row(align=True)
        row.enabled = count >= 2
        for action, label, icon in CANVAS_ALIGNMENT_ACTIONS[first:last]:
            row.operator("node.armory_canvas_align_selection", text=label, icon=icon).action = action
    distribution = layout.column(align=True)
    distribution.enabled = count >= 3
    for action, label, icon in CANVAS_ALIGNMENT_ACTIONS[6:]:
        distribution.operator("node.armory_canvas_align_selection", text=label,
                              icon=icon).action = action


def draw_canvas_snapping(layout, tree):
    row = layout.row(align=True)
    row.prop(tree, "snap_to_grid", text="Grid")
    row.prop(tree, "grid_size", text="Size (px)")
    row = layout.row(align=True)
    row.prop(tree, "snap_rotation", text="Rotation")
    row.prop(tree, "rotation_snap_degrees", text="Degrees")
    layout.prop(tree, "snap_scale", text="Scale")
    row = layout.row(align=True)
    row.prop(tree, "smart_snap", text="Smart Alignment")
    row.prop(tree, "smart_snap_distance", text="Distance")


class CanvasHeaderPopover:
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'HEADER'

    @classmethod
    def poll(cls, context):
        return canvas_shortcut_tree(context) is not None


class NODE_PT_armory_canvas_header_snapping(CanvasHeaderPopover, Panel):
    bl_label = "Snapping"

    def draw(self, context):
        draw_canvas_snapping(self.layout, canvas_shortcut_tree(context))


class NODE_PT_armory_canvas_header_align(CanvasHeaderPopover, Panel):
    bl_label = "Align"

    def draw(self, context):
        draw_canvas_alignment(self.layout, canvas_shortcut_tree(context))


_canvas_outline_taps = {}


class NODE_OT_armory_canvas_toggle_selected_outline(Operator):
    bl_idname = "node.armory_canvas_toggle_selected_outline"
    bl_label = "Toggle Outline Selected"
    bl_description = "Tap to toggle the selection outline. Double-tap to show transform gizmos"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and tree.is_editable and getattr(context.region, "type", None) == 'WINDOW'

    def invoke(self, context, event):
        if getattr(event, "is_repeat", False):
            return {'CANCELLED'}
        tree = canvas_shortcut_tree(context)
        key = (context.area.as_pointer(), tree.session_uid)
        now = perf_counter()
        previous = _canvas_outline_taps.pop(key, None)
        if previous is not None and now - previous <= .35:
            tree.show_gizmos = True
            tree.selected_outline_only = False
            context.area.tag_redraw()
            return {'FINISHED'}
        _canvas_outline_taps[key] = now
        return self.execute(context)

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        tree.selected_outline_only = not tree.selected_outline_only
        context.area.tag_redraw()
        return {'FINISHED'}


def draw_canvas_view_settings(layout, ntree):
    layout.prop(ntree, "show_canvas_overlay", toggle=True, icon='RESTRICT_VIEW_OFF')
    display = layout.column(align=True)
    display.prop(ntree, "canvas_display_mode")
    display.prop(ntree, "drag_display_mode")
    edit_options = layout.row(align=True)
    edit_options.prop(ntree, "edit_only_selected", toggle=True)
    edit_options.prop(ntree, "edit_update_on_finish", toggle=True)
    modes = {ntree.canvas_display_mode, ntree.drag_display_mode}
    if modes & _CANVAS_WIRE_MODES:
        wire = layout.box()
        wire.label(text="Wireframe Color")
        wire.prop(ntree, "wireframe_color_mode", expand=True)
        if ntree.wireframe_color_mode == 'CONSTANT':
            wire.prop(ntree, "wireframe_color", text="")
    if modes & {'FILTERED', 'FILTERED_WIRE'}:
        filters = layout.box()
        filters.label(text="View Filters")
        row = filters.row(align=True)
        for prop in _CANVAS_FILTER_PROPS[:3]:
            row.prop(ntree, prop, toggle=True)
        if 'FILTERED' in modes:
            row = filters.row(align=True)
            for prop in _CANVAS_FILTER_PROPS[3:]:
                row.prop(ntree, prop, toggle=True)
        filters.prop(ntree, "view_placeholders", text="Show Filtered Elements as Boxes", toggle=True)
    row = layout.row(align=True)
    row.prop(ntree, "show_gizmos", text="Gizmos", toggle=True, icon='ORIENTATION_GLOBAL')
    row.prop(ntree, "selected_outline_only", toggle=True)
    color = layout.row()
    color.enabled = ntree.selected_outline_only
    color.prop(ntree, "selected_outline_color", text="")
    row = layout.row(align=True)
    row.prop(ntree, "show_element_names", toggle=True)
    row.prop(ntree, "show_viewport_fps", toggle=True)
    layout.prop(ntree, "menu_navigation")
    row = layout.row(align=True)
    row.prop(ntree, "show_layer_artboards")
    if ntree.show_layer_artboards:
        row.operator("node.armory_canvas_frame", text="", icon='VIEWZOOM').artboards = True
        links = layout.row(align=True)
        links.prop(ntree, "show_artboard_action_links", toggle=True)
        links.prop(ntree, "show_artboard_screen_links", toggle=True)
    layout.prop(ntree, "show_safe_area", toggle=True)
    if ntree.show_safe_area:
        for index, label in enumerate(("Left (%)", "Right (%)", "Top (%)", "Bottom (%)")):
            layout.prop(ntree, "safe_area_percent", index=index, text=label)
    row = layout.row(align=True)
    row.prop(ntree, "hide_node_boxes", toggle=True)
    groups = row.row(align=True)
    groups.enabled = not ntree.hide_node_boxes
    groups.prop(ntree, "color_code_nodes", toggle=True)
    if not ntree.hide_node_boxes and ntree.color_code_nodes:
        colors = (
            ("Basic", "node_color_basic"),
            ("Buttons", "node_color_buttons"),
            ("Inputs", "node_color_inputs"),
            ("Shapes", "node_color_shapes"),
            ("Progress Bars", "node_color_progress"),
        )
        col = layout.column(align=True)
        for label, prop in colors:
            row = col.split(factor=0.45, align=True)
            row.label(text=f"{label}:")
            row.prop(ntree, prop, text="")


class NODE_PT_armory_canvas_header_view(CanvasHeaderPopover, Panel):
    bl_label = "Viewport Draw"

    def draw(self, context):
        tree = canvas_shortcut_tree(context)
        draw_canvas_view_settings(self.layout, tree)
        self.layout.separator()
        draw_canvas_grid_settings(self.layout, tree)


def draw_canvas_simulation_header(self, context):
    tree = canvas_shortcut_tree(context)
    if tree is not None:
        row = self.layout.row(align=True)
        row.operator_context = 'INVOKE_DEFAULT'
        row.popover(panel="NODE_PT_armory_canvas_settings_popup", text="Canvas")
        row.popover(panel="NODE_PT_armory_canvas_header_view", text="Viewport Draw", icon='OVERLAY')
        row.popover(panel="NODE_PT_armory_canvas_header_snapping", text="Snapping", icon='SNAP_ON')
        row.popover(panel="NODE_PT_armory_canvas_header_align", text="Align", icon='ALIGN_CENTER')
        session = _canvas_simulations.get(tree.as_pointer())
        row.operator("node.armory_canvas_simulate", text="Preview",
                     icon='PAUSE' if session is not None else 'PLAY', depress=session is not None)
        if session is not None:
            preview = row.row(align=True)
            preview.operator("node.armory_canvas_preview_resolution", text="", icon='FILE_REFRESH').action = 'ROTATE'
            quick = preview.row(align=True)
            quick.enabled = bool(len(tree.canvas_quick_presets))
            quick.operator("node.armory_canvas_preview_resolution", text="", icon='TRIA_LEFT').action = 'PREV'
            width, height = canvas_preview_resolution(tree)
            preview.operator("node.armory_canvas_size_picker", text=f"{width} × {height}")
            quick = preview.row(align=True)
            quick.enabled = bool(len(tree.canvas_quick_presets))
            quick.operator("node.armory_canvas_preview_resolution", text="", icon='TRIA_RIGHT').action = 'NEXT'
            event = session.get('event')
            if event:
                preview.label(text=f"Event  {event}")
        row.operator("node.export_armory_canvas", text="Export", icon='EXPORT')
        row.operator("node.import_armory_canvas", text="Import", icon='IMPORT')


class NODE_OT_armory_canvas_save_prefab(Operator, ExportHelper):
    bl_idname = "node.armory_canvas_save_prefab"
    bl_label = "Save Prefab"
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})

    target_tree: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        if tree is None:
            return {'CANCELLED'}
        self.target_tree = tree.name
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.target_tree) if self.target_tree else canvas_shortcut_tree(context)
        document = canvas_prefab_document(tree) if tree else {'elements': []}
        if not document['elements']:
            self.report({'WARNING'}, "Select a group or elements to save")
            return {'CANCELLED'}
        try:
            _canvas_atomic_write(bpy.path.abspath(self.filepath), json.dumps(document, ensure_ascii=False, indent=2) + "\n")
        except (OSError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Saved {len(document['elements'])} prefab elements")
        return {'FINISHED'}


class NODE_OT_armory_canvas_refresh_component(Operator):
    bl_idname = "node.armory_canvas_refresh_component"
    bl_label = "Refresh Linked Component"
    bl_options = {'UNDO'}
    node_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        node = tree.nodes.get(self.node_name) if tree else None
        if node is None or not node.get('_component_instance'):
            return {'CANCELLED'}
        try:
            count = refresh_canvas_component(tree, node)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Refreshed text and style on {count} component elements")
        return {'FINISHED'}


def refresh_canvas_component(tree, node):
    instance = node['_component_instance']
    path = bpy.path.abspath(node['_component_source'])
    with open(path, encoding='utf-8-sig') as source:
        document = json.load(source)
    if not isinstance(document, dict) or document.get('version') != 1:
        raise ValueError("Unsupported linked prefab")
    entries = canvas_component_entries(document.get('elements'))
    members = [item for item in get_ordered_canvas_nodes(tree) if item.get('_component_instance') == instance]
    ids = [item.get('_component_element') for item in members]
    if len(ids) != len(entries) or set(ids) != set(entries):
        raise ValueError("Component elements changed. Place a new linked instance to update its structure")
    changes = []
    for item in members:
        entry = entries[item['_component_element']]
        props = entry.get('properties')
        parent_index = entry.get('parent')
        source_elements = document['elements']
        if parent_index is None:
            parent_id = -1
        elif type(parent_index) is int and 0 <= parent_index < len(source_elements):
            parent_id = source_elements[parent_index]['source_id']
        else:
            raise ValueError("Invalid component hierarchy")
        if parent_id != item.get('_component_source_parent'):
            raise ValueError("Component hierarchy changed. Place a new linked instance to update its structure")
        if entry.get('node') != item.bl_idname or not isinstance(props, dict):
            raise ValueError("Component element type changed. Place a new linked instance")
        fields = set()
        if not item.component_override_text:
            fields.add('text_content')
        if not item.component_override_style:
            fields.update({'button_theme_variant', 'opacity', 'use_element_color', 'element_color',
                           'use_text_override', 'color_text', 'use_hover_override', 'color_hover',
                           'use_press_override', 'color_press'})
            fields.update(key + suffix for key in ('element_color', 'color_text', 'color_hover', 'color_press')
                          for suffix in canvas_paint_property_suffixes())
        for field in sorted(fields & props.keys()):
            value = getattr(item, field)
            old = list(value) if getattr(item.bl_rna.properties[field], 'is_array', False) else value
            changes.append((item, field, old, props[field]))
    applied = []
    try:
        for item, field, old, value in changes:
            setattr(item, field, value)
            applied.append((item, field, old))
    except (ValueError, TypeError, RuntimeError):
        for item, field, old in reversed(applied):
            setattr(item, field, old)
        raise
    return len(members)


class NODE_OT_armory_canvas_place_prefab(Operator, ImportHelper):
    bl_idname = "node.armory_canvas_place_prefab"
    bl_label = "Place Prefab"
    bl_options = {'UNDO'}
    linked: BoolProperty(name="Link Component", default=False, options={'SKIP_SAVE'})
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})

    target_tree: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        if tree is None:
            return {'CANCELLED'}
        self.target_tree = tree.name
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.target_tree) if self.target_tree else canvas_shortcut_tree(context)
        if not tree:
            return {'CANCELLED'}
        try:
            path = bpy.path.abspath(self.filepath)
            with open(path, encoding='utf-8-sig') as source:
                count = place_canvas_prefab(tree, json.load(source), path if self.linked else "")
        except (OSError, ValueError, TypeError, RuntimeError, OverflowError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Placed {count} prefab elements")
        return {'FINISHED'}


def canvas_event_trait(tree, class_name, package):
    keywords = set("abstract break case cast catch class continue default do dynamic else enum extends extern false final for function if implements import in inline interface macro new null operator overload override package private public return static super switch this throw true try typedef untyped using var while from to".split())
    def identifier(value):
        return bool(re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value)) and value not in keywords
    if not identifier(class_name) or not class_name[0].isupper():
        raise ValueError("The Haxe filename must start with an uppercase class name")
    if package and not all(identifier(part) and part[0].islower() for part in package.split('.')):
        raise ValueError("Use lowercase Haxe package segments such as arm or arm.ui")
    events = sorted({value for node in get_ordered_canvas_nodes(tree) if canvas_guide_layer(node) is None
                     for prop in ('event_name', 'navigation_focus_event', 'navigation_blur_event', 'navigation_cancel_event')
                     if (value := getattr(node, prop)).strip()})
    names = set()
    callbacks = []
    registrations = []
    for event in events:
        stem = re.sub(r'[^a-zA-Z0-9]+', '_', event).strip('_') or 'event'
        name = 'on_' + stem
        suffix = 2
        while name in names:
            name = f'on_{stem}_{suffix}'
            suffix += 1
        names.add(name)
        literal = json.dumps(event, ensure_ascii=False).replace('$', '\\u0024')
        registrations.append(f'            listeners.push(Event.add({literal}, {name}));')
        callbacks.append(f'    function {name}(): Void {{\n        // Handle the canvas event here.\n    }}')
    start = "package" + (' ' + package if package else '') + ';\n\n'
    code = [
        'import armory.system.Event;', 'import armory.system.Event.TEvent;', 'import iron.Trait;', '',
        f'class {class_name} extends Trait {{', '    var listeners: Array<TEvent> = [];', '',
        '    public function new() {', '        super();', '        notifyOnInit(function() {',
        *registrations, '        });', '        notifyOnRemove(function() {',
        '            for (listener in listeners) Event.removeListener(listener);',
        '            listeners = [];', '        });', '    }', '', '\n\n'.join(callbacks), '}', '',
    ]
    return start + '\n'.join(code)


class NODE_OT_armory_canvas_generate_events(Operator, ExportHelper):
    bl_idname = "node.armory_canvas_generate_events"
    bl_label = "Generate Haxe Event Trait"
    filename_ext = ".hx"
    filter_glob: StringProperty(default="*.hx", options={'HIDDEN'})
    package: StringProperty(name="Haxe Package", default="arm")

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = "CanvasEvents.hx"
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        tree = _resolve_active_canvas_tree(context)
        if not tree:
            return {'CANCELLED'}
        try:
            class_name = os.path.splitext(os.path.basename(self.filepath))[0]
            _canvas_atomic_write(self.filepath, canvas_event_trait(tree, class_name, self.package.strip()))
        except (ValueError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"Generated {class_name}.hx")
        return {'FINISHED'}


_canvas_gradient_tools = {}


def canvas_active_gradient_tool(tree):
    if tree.as_pointer() in _canvas_simulations or not tree.show_canvas_overlay:
        return None
    node = tree.nodes.active
    tool = _canvas_gradient_tools.get(tree.session_uid)
    if (tool is None or not isinstance(node, ArmoryCanvasNodeBase) or node.name != tool[0]
            or not node.select or element_selection_locked(node) or not node.is_effectively_visible()
            or getattr(node, tool[1] + "_paint") != 'GRAD'):
        return None
    return node, tool[1]


def canvas_gradient_tool_frame(tree, node, view):
    if node == tree:
        width, height = canvas_preview_size(tree)
        top = canvas_view_top(tree)
        points = ((0, top - height), (width, top - height), (width, top), (0, top))
    else:
        points = canvas_interaction_corners(tree, node, visual=True)
    corners = [Vector(view.view_to_region(*point, clip=False)) for point in points]
    origin = corners[3]
    return origin, corners[2] - origin, corners[0] - origin


def canvas_gradient_stop_positions(color):
    center = Vector(color.origin)
    axis = Vector((math.cos(color.angle), math.sin(color.angle))) * canvas_gradient_distance(color)
    if color.kind == 'LINEAR':
        return center - axis * .5, center + axis * .5
    return center, center + axis


def canvas_gradient_tool_handles(frame, color):
    origin, x_axis, y_axis = frame
    start, end = canvas_gradient_stop_positions(color)
    locations = [start, end, *(start.lerp(end, position) for position, _ in color.stops)]
    return tuple(origin + x_axis * u + y_axis * v for u, v in locations)


def canvas_gradient_drag_values(color, handle, position):
    start, end = canvas_gradient_stop_positions(color)
    if color.kind != 'LINEAR' and handle == 0:
        return tuple(position), color.angle, color.distance
    if handle == 0:
        start = position
    else:
        end = position
    direction = end - start
    center = (start + end) * .5 if color.kind == 'LINEAR' else start
    angle = math.atan2(direction.y, direction.x) if direction.length > 1e-5 else color.angle
    return tuple(center), angle, max(.001, direction.length / color.scale)


def draw_canvas_gradient_tool(shader, tree, node, slot, view):
    color = canvas_paint_color(node, slot)
    handles = canvas_gradient_tool_handles(canvas_gradient_tool_frame(tree, node, view), color)
    shader.bind()
    gpu.state.line_width_set(3)
    shader.uniform_float("color", (.07, .08, .10, 1))
    batch_for_shader(shader, 'LINES', {"pos": handles[:2]}).draw(shader)
    gpu.state.line_width_set(1)
    shader.uniform_float("color", (.96, .97, 1, 1))
    batch_for_shader(shader, 'LINES', {"pos": handles[:2]}).draw(shader)
    for point, ink in zip(handles, (color, color.end, *(ink for _, ink in color.stops))):
        swatch = display_rgba(tuple(ink))
        draw_square_handle(shader, point, 6, (*swatch[:3], 1), (.96, .97, 1, 1))


class NODE_OT_armory_canvas_gradient_stops(Operator):
    bl_idname = "node.armory_canvas_gradient_stops"
    bl_label = "Edit Gradient Stops"
    bl_options = {'INTERNAL', 'UNDO'}

    node_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    slot: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    action: EnumProperty(items=[('ADD', "Add Stop", ""), ('REMOVE', "Remove Stop", "")])
    index: IntProperty(min=0)

    def execute(self, context):
        owner = NODE_OT_armory_canvas_gradient_tool.get_node(self, context)
        if owner is None:
            return {'CANCELLED'}
        color = canvas_paint_color(owner, self.slot)
        stops = list(color.stops)
        if self.action == 'ADD':
            if len(stops) >= _CANVAS_GRADIENT_EXTRA_STOPS:
                return {'CANCELLED'}
            positions = [position for position, _ in canvas_gradient_samples(color)]
            start, end = max(zip(positions, positions[1:]), key=lambda pair: pair[1] - pair[0])
            position = (start + end) * .5
            stops.append((position, canvas_gradient_mix(color, position)))
        elif self.index < len(stops):
            stops.pop(self.index)
        else:
            return {'CANCELLED'}
        for index, (position, ink) in enumerate(stops):
            pos_prop, color_prop = canvas_gradient_stop_properties(self.slot, index)
            setattr(owner, pos_prop, position)
            setattr(owner, color_prop, ink)
        setattr(owner, self.slot + "_stop_count", len(stops))
        return {'FINISHED'}


class NODE_OT_armory_canvas_gradient_tool(Operator):
    bl_idname = "node.armory_canvas_gradient_tool"
    bl_label = "Edit Gradient"
    bl_description = "Show gradient handles for this color. Drag a handle to position it or double-click to edit its color"
    bl_options = {'UNDO', 'INTERNAL'}

    node_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    slot: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    action: EnumProperty(items=[
        ('SELECT', "Toggle Handles", ""), ('DRAG', "Move Handle", ""), ('COLOR', "Edit Stop Color", ""),
    ], default='SELECT', options={'HIDDEN', 'SKIP_SAVE'})
    handle: IntProperty(min=0, max=_CANVAS_GRADIENT_EXTRA_STOPS + 1, options={'HIDDEN', 'SKIP_SAVE'})

    def get_node(self, context):
        tree = canvas_shortcut_tree(context)
        if tree is None or not tree.is_editable or tree.as_pointer() in _canvas_simulations:
            return None
        node = tree.nodes.get(self.node_name)
        if (isinstance(node, ArmoryCanvasNodeBase) and self.slot in CANVAS_ELEMENT_COLOR_LABELS
                and getattr(node, self.slot + "_paint") == 'GRAD' and not element_selection_locked(node)):
            return node
        return None

    def execute(self, context):
        node = self.get_node(context)
        if node is None or self.action != 'SELECT':
            return {'CANCELLED'}
        tree = node if isinstance(node, ArmoryCanvasTree) else node.id_data
        key = (self.node_name, self.slot)
        if _canvas_gradient_tools.get(tree.session_uid) == key:
            _canvas_gradient_tools.pop(tree.session_uid)
        else:
            if node != tree:
                activate_canvas_node(tree, node, exclusive=False)
            _canvas_gradient_tools[tree.session_uid] = key
        context.area.tag_redraw()
        return {'FINISHED'}

    def invoke(self, context, event):
        if self.action == 'SELECT':
            return self.execute(context)
        node = self.get_node(context)
        if node is None:
            return {'CANCELLED'}
        if self.action == 'COLOR':
            return context.window_manager.invoke_popup(self, width=250)
        self.initial = canvas_paint_color(node, self.slot)
        if self.handle >= 2 + len(self.initial.stops):
            return {'CANCELLED'}
        tree = node if isinstance(node, ArmoryCanvasTree) else node.id_data
        view = context.region.view2d
        frame = canvas_gradient_tool_frame(tree, node, view)
        origin, x_axis, y_axis = frame
        # Use canvas units for the same guide threshold and grid origin as other transforms.
        point = lambda screen: Vector(view.region_to_view(*screen))
        self.frame_origin = point(origin)
        self.axes = Matrix((point(origin + x_axis) - self.frame_origin,
                            point(origin + y_axis) - self.frame_origin)).transposed()
        self.inverse = self.axes.inverted_safe()
        self.mouse_origin = point((event.mouse_region_x, event.mouse_region_y))
        self.initial_handle = point(canvas_gradient_tool_handles(frame, self.initial)[self.handle])
        self.targets = canvas_snap_targets(tree, [] if node == tree else [node])
        if node != tree:
            self.targets.append(canvas_bounds(canvas_interaction_corners(tree, node, visual=True)))
        self.region_key = context.region.as_pointer()
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        node = self.get_node(context)
        if node is None:
            return
        if self.handle >= 2:
            if self.handle - 2 < getattr(node, self.slot + "_stop_count"):
                position, color = canvas_gradient_stop_properties(self.slot, self.handle - 2)
                self.layout.prop(node, color)
                self.layout.prop(node, position, slider=True)
        else:
            self.layout.prop(node, self.slot if self.handle == 0 else self.slot + "_end",
                             text="Start" if self.handle == 0 else "End")

    def modal(self, context, event):
        node = self.get_node(context)
        if node is None:
            _canvas_guides.pop(self.region_key, None)
            return {'CANCELLED'}
        if event.type in {'ESC', 'RIGHTMOUSE', 'WINDOW_DEACTIVATE'}:
            if self.handle >= 2:
                position, _ = canvas_gradient_stop_properties(self.slot, self.handle - 2)
                setattr(node, position, self.initial.stops[self.handle - 2][0])
            else:
                self.set_geometry(node, self.initial.origin, self.initial.angle, self.initial.distance)
                setattr(node, self.slot + "_gradient_scale", self.initial.scale)
            _canvas_guides.pop(self.region_key, None)
            context.area.tag_redraw()
            return {'CANCELLED'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            _canvas_guides.pop(self.region_key, None)
            context.area.tag_redraw()
            return {'FINISHED'}
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            self.update_handle(context, event, node)
            context.area.tag_redraw()
        return {'RUNNING_MODAL'}

    def update_handle(self, context, event, node):
        tree = node if isinstance(node, ArmoryCanvasTree) else node.id_data
        view = context.region.view2d
        cursor = Vector(view.region_to_view(event.mouse_region_x, event.mouse_region_y))
        target = self.initial_handle + cursor - self.mouse_origin
        bounds = tuple((value, value) for value in target)
        correction, aligned = canvas_alignment_snap(tree, context.region, bounds, Vector((0, 0)),
                                                    self.targets, bypass=event.ctrl)
        target += correction
        step = canvas_grid_snap_step(tree)
        if tree.snap_to_grid and not event.ctrl:
            target.x = snap_val(target.x, step, not aligned[0])
            top = canvas_view_top(tree)
            target.y = top - snap_val(top - target.y, step, not aligned[1])
        position = self.inverse @ (target - self.frame_origin)
        start, end = canvas_gradient_stop_positions(self.initial)
        axis = end - start
        if self.handle >= 2:
            factor = (position - start).dot(axis) / max(1e-8, axis.length_squared)
            prop, _ = canvas_gradient_stop_properties(self.slot, self.handle - 2)
            setattr(node, prop, max(.001, min(.999, factor)))
            return
        if event.shift:
            pivot = Vector(self.initial.origin)
            span = self.inverse @ (target - self.frame_origin) - pivot
            direction = axis.normalized() * (-1 if self.handle == 0 and self.initial.kind == 'LINEAR' else 1)
            if self.handle == 0 and self.initial.kind != 'LINEAR':
                return
            start_span = (self.initial_handle - self.frame_origin) - self.axes @ pivot
            pixel_direction = (self.axes @ direction).normalized()
            length = (self.axes @ span).dot(pixel_direction)
            if tree.snap_scale and not event.ctrl and not any(aligned):
                length = snap_val(length, step, True)
            scale = self.initial.scale * length / max(.001, start_span.length)
            self.set_geometry(node, self.initial.origin, self.initial.angle, self.initial.distance)
            setattr(node, self.slot + "_gradient_scale", max(.01, scale))
            return
        setattr(node, self.slot + "_gradient_scale", self.initial.scale)
        origin, angle, distance = canvas_gradient_drag_values(self.initial, self.handle, position)
        moving_center = self.handle == 0 and self.initial.kind != 'LINEAR'
        if not moving_center and not any(aligned):
            if tree.snap_rotation and not event.ctrl:
                angle = snap_canvas_rotation(tree, angle)
            direction = Vector((math.cos(angle), math.sin(angle)))
            if tree.snap_scale and not event.ctrl:
                units = max(.001, (self.axes @ direction).length) * self.initial.scale
                distance = max(.001, snap_val(distance * units, step, True) / units)
            if self.initial.kind == 'LINEAR':
                anchor = end if self.handle == 0 else start
                shift = direction * distance * self.initial.scale * .5
                origin = tuple(anchor - shift if self.handle == 0 else anchor + shift)
        self.set_geometry(node, origin, angle, distance)

    def set_geometry(self, node, origin, angle, distance):
        setattr(node, self.slot + "_origin", origin)
        setattr(node, self.slot + "_angle", angle)
        setattr(node, self.slot + "_distance", distance)


def canvas_editor_hit_candidates(tree, order, point):
    bounds = _canvas_draw_cache.setdefault('editor_hit_bounds', {})
    for node in reversed(order):
        if node not in bounds:
            bounds[node] = canvas_bounds(get_element_corners_view(node, tree)[0])
        (left, right), (bottom, top) = bounds[node]
        if left <= point[0] <= right and bottom <= point[1] <= top:
            yield node


class NODE_OT_armory_canvas_gizmo(Operator):
    bl_idname = "node.armory_canvas_gizmo"
    bl_label = "Interact with Armory Canvas"
    bl_options = {'REGISTER', 'UNDO'}

    mode: StringProperty(default='NONE')

    def invoke(self, context, event):
        space = context.space_data
        if not space or space.type != 'NODE_EDITOR' or space.tree_type != 'ArmoryCanvasTreeType':
            return {'PASS_THROUGH'}

        ntree = space.edit_tree
        if not ntree or not getattr(ntree, "show_canvas_overlay", True):
            return {'PASS_THROUGH'}

        with canvas_geometry_scope(ntree):
            return self.invoke_in_view(context, event, ntree)

    def invoke_in_view(self, context, event, ntree):
        v2d = context.region.view2d
        mouse_r = Vector((event.mouse_region_x, event.mouse_region_y))
        active = ntree.nodes.active
        show_gizmos = ntree.show_gizmos and not ntree.selected_outline_only and ntree.as_pointer() not in _canvas_simulations

        draw_order = canvas_paint_order(ntree)
        mouse_v = v2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
        if ntree.show_layer_artboards and ntree.as_pointer() not in _canvas_simulations:
            layer = canvas_artboard_at(ntree, mouse_v)
            if layer is not None:
                if event.value == 'DOUBLE_CLICK' and ntree.is_editable and canvas_open_artboard(ntree, layer):
                    bpy.ops.node.armory_canvas_frame()
                    context.area.tag_redraw()
                    return {'FINISHED'}
                return {'PASS_THROUGH'}

        if event.ctrl and event.alt:
            if (not show_gizmos or not isinstance(active, ArmoryCanvasNodeBase)
                    or not active.select or element_selection_locked(active)
                    or not active.is_effectively_visible()):
                return {'PASS_THROUGH'}
            self._start_transform(context, event, active, 'PIVOT', canvas_element_pose(active, ntree)[0])
            self.start_pivot = tuple(active.pivot)
            self.pivot_origin = Vector(canvas_pivot_view(active, ntree))
            self.pivot_targets = [canvas_bounds(get_element_corners_view(active, ntree)[0]),
                                  *canvas_snap_targets(ntree, [active])]
            return {'RUNNING_MODAL'}

        if show_gizmos:
            for group, center in reversed(list(canvas_group_badges(ntree, v2d, draw_order))):
                if max(abs(mouse_r.x - center[0]), abs(mouse_r.y - center[1])) <= 8:
                    if event.value == 'DOUBLE_CLICK':
                        set_canvas_group_locked(group, False, True)
                    elif event.shift:
                        set_canvas_group_locked(group, not (group.children_locked if node_has_children(group) else group.group_locked), True)
                    else:
                        set_canvas_group_locked(group, not (group.children_locked if node_has_children(group) else group.group_locked))
                    context.area.tag_redraw()
                    return {'FINISHED'}

        gradient = canvas_active_gradient_tool(ntree)
        if gradient is not None:
            node, slot = gradient
            frame = canvas_gradient_tool_frame(ntree, node, v2d)
            handles = canvas_gradient_tool_handles(frame, canvas_paint_color(node, slot))
            for handle in sorted(range(len(handles)), key=lambda index: (mouse_r - handles[index]).length):
                if (mouse_r - handles[handle]).length <= 10:
                    return bpy.ops.node.armory_canvas_gradient_tool(
                        'INVOKE_DEFAULT', node_name="" if node == ntree else node.name, slot=slot, handle=handle,
                        action='COLOR' if event.value == 'DOUBLE_CLICK' else 'DRAG',
                    )

        if event.value == 'DOUBLE_CLICK':
            for node in reversed(draw_order):
                if ((int(node.armory_type) in TEXT_CAPABLE_TYPES or canvas_has_window_title(node)) and node.is_effectively_visible()
                        and not canvas_guide_blocks_pointer(node)
                        and canvas_point_in_visible_node(ntree, node, mouse_v, interaction=True)):
                    return bpy.ops.node.armory_canvas_edit_label('INVOKE_DEFAULT', target=node.name)
            return {'PASS_THROUGH'}

        selected, scalable, quad = canvas_scale_selection(ntree) if show_gizmos else ((), (), ())
        multi_scale = len(selected) > 1
        if quad:
            corners, edges, circles = canvas_scale_controls(quad, v2d)
            if multi_scale:
                for mode, point in zip((True, False), circles):
                    if (mouse_r - point).length <= 8:
                        ntree.proportional_gizmo_scale = mode
                        context.region.tag_redraw()
                        return {'FINISHED'}
            if scalable:
                handles = [(i, False, point) for i, point in enumerate(edges)
                           if any(canvas_resize_axes(node)[1 - i % 2] for node in scalable)]
                if multi_scale:
                    handles += [(i, True, point) for i, point in enumerate(corners)]
                for index, corner, point in sorted(handles, key=lambda item: (mouse_r - item[2]).length):
                    offset = mouse_r - point
                    if not corner:
                        edge = corners[(index + 1) % 4] - corners[index]
                        direction = edge.normalized()
                        along = offset.dot(direction)
                        offset -= direction * max(-min(7, edge.length * .25),
                                                  min(7, edge.length * .25, along))
                    if offset.length <= (8 if corner else 5):
                        self._start_box_scale(context, event, scalable, quad, index, corner, multi_scale)
                        return {'RUNNING_MODAL'}

        if not event.shift and _canvas_draw_cache['has_scroll']:
            for node in canvas_editor_hit_candidates(ntree, draw_order, mouse_v):
                if (not node.is_effectively_visible() or canvas_guide_blocks_pointer(node)
                        or not canvas_point_in_visible_node(ntree, node, mouse_v)):
                    continue
                for axis, track, thumb, travel, limit in canvas_scroll_bars(ntree, node):
                    if travel > 0 and all(lo <= mouse_v[i] <= hi for i, (lo, hi) in enumerate(track)):
                        self.mode = 'SCROLL'
                        self.target_node = node
                        self.scroll_axis = axis
                        self.scroll_start = mouse_v[axis]
                        self.scroll_value = canvas_scroll_offset(node)[axis]
                        self.scroll_original = self.scroll_value
                        self.scroll_factor = limit / travel * (1 if axis == 0 else -1)
                        self.scroll_limit = limit
                        if not thumb[axis][0] <= self.scroll_start <= thumb[axis][1]:
                            center = sum(thumb[axis]) / 2
                            node.preview_scroll[axis] = max(0, min(limit, self.scroll_value + (self.scroll_start - center) * self.scroll_factor))
                            self.scroll_value = node.preview_scroll[axis]
                        context.window_manager.modal_handler_add(self)
                        context.area.tag_redraw()
                        return {'RUNNING_MODAL'}
                break
        if show_gizmos and not event.shift:
            target = parent_gizmo_position(ntree, active, v2d)
            if target is not None and (mouse_r - Vector(target[1])).length <= 8:
                activate_canvas_node(ntree, target[0], reveal=True)
                context.area.tag_redraw()
                return {'FINISHED'}
            width, height = canvas_preview_size(ntree)
            corner = Vector(v2d.view_to_region(
                width, canvas_view_top(ntree) - height, clip=False))
            if (mouse_r - corner).length <= 10:
                self.mode = 'RESIZE_CANVAS'
                self.start_size = (ntree.canvas_width, ntree.canvas_height)
                self.resize_factor = 100.0 / ntree.canvas_resolution_scale
                self.start_mouse_v = Vector(v2d.region_to_view(*mouse_r))
                self.had_view_top = '_canvas_view_top' in ntree
                self.start_dirty = ntree.is_dirty
                context.window_manager.modal_handler_add(self)
                return {'RUNNING_MODAL'}
        if (show_gizmos and not multi_scale and not event.shift and isinstance(active, ArmoryCanvasNodeBase) and active.select
                and not element_selection_locked(active)
                and active.is_effectively_visible()
                and canvas_visible_bounds(ntree, active) is not None):
            corners_v, center_v, rot_v = get_element_corners_view(active, ntree)
            rot_r = Vector(v2d.view_to_region(*rot_v, clip=False))
            if (mouse_r - rot_r).length < 14.0:
                self._start_transform(context, event, active, 'ROTATE', center_v)
                return {'RUNNING_MODAL'}

            if active_layout_parent(active) is not None:
                if any(canvas_resize_axes(active)):
                    for idx, corner in enumerate(corners_v):
                        if (mouse_r - Vector(v2d.view_to_region(*corner, clip=False))).length < 14:
                            self._start_box_scale(context, event, [active], tuple(map(Vector, corners_v)), idx, True, False)
                            return {'RUNNING_MODAL'}
            else:
                for idx, corner in enumerate(corners_v):
                    corner_r = Vector(v2d.view_to_region(*corner, clip=False))
                    if (mouse_r - corner_r).length < 14.0:
                        self._start_transform(context, event, active, 'SCALE_CORNER',
                                              center_v, corner_idx=idx, corners_v=corners_v)
                        return {'RUNNING_MODAL'}

        for node in canvas_editor_hit_candidates(ntree, draw_order, mouse_v):
            if canvas_is_layer(node) or not node.is_effectively_visible() or canvas_guide_blocks_pointer(node):
                continue
            if canvas_point_in_visible_node(ntree, node, mouse_v):
                node = locked_group_for(node) or node
                if element_selection_locked(node):
                    continue
                _corners, center_v, _rotate = get_element_corners_view(node, ntree)
                if event.shift:
                    if node.select:
                        node.select = False
                        if ntree.nodes.active == node:
                            selected = canvas_selected_nodes(ntree)
                            activate_canvas_node(ntree, selected[-1] if selected else None, exclusive=False)
                    else:
                        activate_canvas_node(ntree, node, exclusive=False, reveal=True)
                    context.area.tag_redraw()
                    return {'FINISHED'}
                move_selection = canvas_movable_selection(ntree) if node.select else []
                activate_canvas_node(ntree, node, exclusive=len(move_selection) < 2, reveal=True)

                if canvas_position_locked(node) or layout_child_position(ntree, node) is not None:
                    context.area.tag_redraw()
                    return {'FINISHED'}
                self._start_transform(context, event, node, 'MOVE', center_v, moving=move_selection)
                if context.area:
                    context.area.tag_redraw()
                return {'RUNNING_MODAL'}

        if point_in_quad(mouse_v, canvas_box_points(canvas_art_bounds(ntree))):
            return bpy.ops.node.armory_canvas_marquee('INVOKE_DEFAULT')
        return {'PASS_THROUGH'}

    def _start_box_scale(self, context, event, nodes, quad, index, corner, multi):
        tree = nodes[0].id_data
        self.mode = 'SCALE_BOX'
        self.start_dirty = tree.is_dirty
        self.region_key = context.region.as_pointer()
        self.scale_axes = ((quad[1] - quad[0]).normalized(), (quad[3] - quad[0]).normalized())
        if corner:
            self.scale_handle = quad[index]
            self.scale_anchor = quad[(index + 2) % 4]
            self.scale_enabled_axes = (True, True)
        else:
            self.scale_handle = (quad[index] + quad[(index + 1) % 4]) * .5
            self.scale_anchor = (quad[(index + 2) % 4] + quad[(index + 3) % 4]) * .5
            self.scale_enabled_axes = (index % 2 == 1, index % 2 == 0)
        self.scale_start_mouse = Vector(context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y))
        self.scale_multi = multi
        self.scale_targets = canvas_snap_targets(tree, nodes) if tree.smart_snap else ()
        self.scale_states = {
            node: (canvas_element_pose(node, tree)[0].copy(), node.width, node.height,
                   node.pos_x, node.pos_y, {key: node.get(key) for key in
                   ('width', 'height', '_stretch_width', '_stretch_height')})
            for node in nodes
        }
        context.window_manager.modal_handler_add(self)

    def _update_box_scale(self, context, event, tree, mouse):
        handle = self.scale_handle + mouse - self.scale_start_mouse
        point = tuple((value, value) for value in handle)
        correction, snapped = canvas_alignment_snap(tree, context.region, point, Vector((0, 0)),
                                                     self.scale_targets, bypass=event.ctrl)
        original = self.scale_handle - self.scale_anchor
        current = handle + correction - self.scale_anchor
        factors = [1.0, 1.0]
        for i, axis in enumerate(self.scale_axes):
            if self.scale_enabled_axes[i]:
                span = original.dot(axis)
                size = current.dot(axis) * (1 if span > 0 else -1)
                grid = tree.snap_scale and not event.ctrl and not any(snapped)
                factors[i] = max(1, snap_val(size, canvas_grid_snap_step(tree), grid)) / max(1, abs(span))
        proportional = event.shift or (self.scale_multi and tree.proportional_gizmo_scale)
        if not self.scale_multi:
            node = next(iter(self.scale_states))
            proportional |= int(node.armory_type) == 1 and node.keep_aspect_ratio and not node.slice_enabled
        if proportional:
            factor = max((factors[i] for i in range(2) if self.scale_enabled_axes[i]),
                         key=lambda value: abs(value - 1))
            factors = [factor, factor]
        sx, sy = factors
        for node, (center, width, height, _, _, _) in self.scale_states.items():
            relative = center - self.scale_anchor
            target = self.scale_anchor.copy()
            for axis, factor in zip(self.scale_axes, factors):
                target += axis * relative.dot(axis) * factor
            changes = {axis: clamp_canvas_size(node, index, round(size * factor))
                       for index, (axis, size, factor, editable) in enumerate(zip(
                           ('width', 'height'), (width, height), (sx, sy), canvas_resize_axes(node)))
                       if editable and (self.scale_enabled_axes[index] or proportional)}
            set_canvas_transform(node, **changes)
            if active_layout_parent(node) is None:
                if not self.scale_multi and int(node.armory_type) == 1 and node.keep_aspect_ratio and not node.slice_enabled:
                    target = center
                canvas_reposition_visual_center(tree, node, target)

    def _update_pivot(self, context, tree, mouse):
        node = self.target_node
        target = self.pivot_origin + mouse - self.start_mouse_v
        point = tuple((value, value) for value in target)
        correction, snapped = canvas_alignment_snap(tree, context.region, point, Vector((0, 0)),
                                                     self.pivot_targets)
        target += correction
        if tree.snap_to_grid:
            target.x = snap_val(target.x, tree.grid_size, not snapped[0])
            top = canvas_view_top(tree)
            target.y = top - snap_val(top - target.y, tree.grid_size, not snapped[1])
        center, angle = canvas_element_pose(node, tree)
        offset = target - center
        local = transform_point(offset.x, offset.y, Vector((0, 0)), math.cos(angle), -math.sin(angle))
        width, height = self.start_size
        pivot = tuple(max(0.0, min(1.0, value)) for value in (.5 + local[0] / width, .5 + local[1] / height))
        if any(abs(old - new) > 1e-6 for old, new in zip(node.pivot, pivot)):
            node.pivot = pivot
            if active_layout_parent(node) is None:
                canvas_reposition_visual_center(tree, node, center)

    def _start_transform(self, context, event, node, mode, center_v, corner_idx=0, corners_v=None, moving=None):
        self.mode = mode
        self.target_node = node
        v2d = context.region.view2d
        self.start_mouse_v = Vector(v2d.region_to_view(event.mouse_region_x, event.mouse_region_y))
        tree = node.id_data
        self.region_key = context.region.as_pointer()
        self.start_dirty = tree.is_dirty
        moving = moving if moving and node in moving else [node]
        self.move_positions = {target: (target.pos_x, target.pos_y) for target in moving}
        if mode == 'MOVE':
            self.move_delta = (0, 0)
            self.move_parent_rotations = {
                target: canvas_element_pose(target, tree)[1] + target.rotation for target in moving
            }
        if mode == 'MOVE':
            self.move_mouse_start = (event.mouse_region_x, event.mouse_region_y)
            self.start_bounds = None
            context.window_manager.modal_handler_add(self)
            return
        self.start_bounds = canvas_bounds(get_element_corners_view(node, tree)[0])
        self.snap_targets = canvas_snap_targets(tree, moving) if mode == 'SCALE_CORNER' and tree.smart_snap else ()
        self.start_pos = (node.pos_x, node.pos_y)
        self.start_size = (max(1, node.width), max(1, node.height))
        self.start_stored_size = {key: node.get(key) for key in ('width', 'height', '_stretch_width', '_stretch_height')}
        self.start_rot = node.rotation
        self.center_v = Vector(center_v)
        self.rotation_pivot = Vector(canvas_pivot_view(node, tree))
        self.start_vec = self.start_mouse_v - self.rotation_pivot

        if mode == 'SCALE_CORNER' and corners_v is not None:
            self.corner_idx = corner_idx
            opp_idx = (corner_idx + 2) % 4
            self.anchor_v = Vector(corners_v[opp_idx])
            signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            self.sign_x, self.sign_y = signs[corner_idx]

            _, angle = canvas_element_pose(node, tree)
            self.parent_angle = angle + node.rotation
            wx, wy = node.get_world_pos(tree)
            self.layout_center = Vector((wx + node.width / 2, canvas_view_top(tree) - wy - node.height / 2))
            self.right_axis = Vector((math.cos(angle), math.sin(angle)))
            self.up_axis = Vector((-math.sin(angle), math.cos(angle)))
            self.aspect_ratio = self.start_size[0] / float(self.start_size[1])

        context.window_manager.modal_handler_add(self)

    def modal(self, context, event):
        if self.mode not in {'MOVE', 'ROTATE', 'SCALE_CORNER', 'SCALE_BOX'}:
            return self.modal_transform(context, event)
        tree = context.space_data.edit_tree
        key = self.region_key
        if event.type == 'WINDOW_DEACTIVATE':
            event = SimpleNamespace(type='ESC', value='PRESS')
        if event.type == 'MOUSEMOVE':
            _canvas_transform_edits[key] = tree.as_pointer()
            if tree.edit_update_on_finish and self.mode != 'MOVE':
                values = {}
                with canvas_transform_preview(values):
                    result = self.modal_transform(context, event)
                _canvas_pending_transforms[key] = values
                context.region.tag_redraw()
                return result
        if key in _canvas_pending_transforms:
            if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'RELEASE':
                for node, values in _canvas_pending_transforms.pop(key).items():
                    for field, value in values.items():
                        node[field] = value
                    mark_tree_dirty(node, context)
            elif event.type in {'ESC', 'RIGHTMOUSE'}:
                _canvas_pending_transforms.pop(key, None)
                _canvas_transform_edits.pop(key, None)
                _canvas_guides.pop(key, None)
                context.area.tag_redraw()
                return {'CANCELLED'}
        result = self.modal_transform(context, event)
        if 'RUNNING_MODAL' not in result:
            _canvas_transform_edits.pop(key, None)
        return result

    def modal_transform(self, context, event):
        ntree = context.space_data.edit_tree
        if self.mode in {'SCALE_BOX', 'PIVOT'}:
            if event.type == 'MOUSEMOVE':
                mouse = Vector(context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y))
                if self.mode == 'SCALE_BOX':
                    self._update_box_scale(context, event, ntree, mouse)
                else:
                    self._update_pivot(context, ntree, mouse)
                context.region.tag_redraw()
            elif event.type in {'ESC', 'RIGHTMOUSE'}:
                if self.mode == 'SCALE_BOX':
                    for node, (_, _, _, x, y, stored) in self.scale_states.items():
                        node.pos_x, node.pos_y = x, y
                        for key, value in stored.items():
                            if value is None:
                                node.pop(key, None)
                            else:
                                node[key] = value
                else:
                    self.target_node.pivot = self.start_pivot
                    self.target_node.pos_x, self.target_node.pos_y = self.start_pos
                invalidate_canvas_geometry(ntree)
                ntree.is_dirty = self.start_dirty
                _canvas_guides.pop(self.region_key, None)
                context.area.tag_redraw()
                return {'CANCELLED'}
            elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'RELEASE':
                _canvas_guides.pop(self.region_key, None)
                context.area.tag_redraw()
                return {'FINISHED'}
            return {'RUNNING_MODAL'}
        if self.mode == 'SCROLL':
            if event.type in {'ESC', 'RIGHTMOUSE'}:
                self.target_node.preview_scroll[self.scroll_axis] = self.scroll_original
                context.area.tag_redraw()
                return {'CANCELLED'}
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                return {'FINISHED'}
            if event.type == 'MOUSEMOVE':
                point = context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
                amount = self.scroll_value + (point[self.scroll_axis] - self.scroll_start) * self.scroll_factor
                self.target_node.preview_scroll[self.scroll_axis] = max(0, min(self.scroll_limit, amount))
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if self.mode == 'RESIZE_CANVAS':
            if event.type == 'MOUSEMOVE':
                mouse = Vector(context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y))
                delta = (mouse - self.start_mouse_v) * self.resize_factor
                use_snap = ntree.snap_to_grid and not event.ctrl
                dw, dh = delta.x, -delta.y
                if ntree.canvas_resolution_rotated:
                    dw, dh = dh, dw
                ntree.canvas_width = max(64, snap_val(self.start_size[0] + dw, canvas_grid_snap_step(ntree), use_snap))
                ntree.canvas_height = max(64, snap_val(self.start_size[1] + dh, canvas_grid_snap_step(ntree), use_snap))
                context.area.tag_redraw()
            elif event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                return {'FINISHED'}
            elif event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
                ntree.canvas_width, ntree.canvas_height = self.start_size
                if not self.had_view_top:
                    ntree.pop('_canvas_view_top', None)
                ntree.is_dirty = self.start_dirty
                context.area.tag_redraw()
                return {'CANCELLED'}
            return {'RUNNING_MODAL'}

        if event.type == 'MOUSEMOVE':
            v2d = context.region.view2d
            cur_v = Vector(v2d.region_to_view(event.mouse_region_x, event.mouse_region_y))
            node = self.target_node
            ch = canvas_view_top(ntree)

            use_snap = ntree.snap_to_grid and not event.ctrl
            g_step = canvas_grid_snap_step(ntree)
            old_guides = _canvas_guides.get(self.region_key, [])
            changed = False

            if self.mode == 'MOVE':
                if self.start_bounds is None:
                    if max(abs(x - y) for x, y in zip(self.move_mouse_start, (event.mouse_region_x, event.mouse_region_y))) < 3:
                        return {'RUNNING_MODAL'}
                    with canvas_geometry_scope(ntree):
                        self.start_bounds = canvas_union_bounds([
                            canvas_bounds(get_element_corners_view(target, ntree)[0]) for target in self.move_positions])
                        self.snap_targets = canvas_snap_targets(ntree, self.move_positions) if ntree.smart_snap else ()
                delta = cur_v - self.start_mouse_v
                delta, snapped = canvas_alignment_snap(
                    ntree, context.region, self.start_bounds, delta, self.snap_targets, bypass=event.ctrl)
                start_x, start_y = self.move_positions[self.target_node]
                raw_x, raw_y = start_x + delta.x, start_y - delta.y
                dx = snap_val(raw_x, g_step, use_snap and not snapped[0]) - start_x
                dy = snap_val(raw_y, g_step, use_snap and not snapped[1]) - start_y
                changed = self.move_delta != (dx, dy)
                self.move_delta = (dx, dy)
                if dx or dy:
                    offsets = {
                        target: (dx * math.cos(angle) + dy * math.sin(angle),
                                 dx * math.sin(angle) - dy * math.cos(angle))
                        for target, angle in self.move_parent_rotations.items()
                    }
                    _canvas_move_previews[self.region_key] = {
                        'roots': self.move_positions, 'offsets': offsets
                    }
                else:
                    _canvas_move_previews.pop(self.region_key, None)

            elif self.mode == 'SCALE_CORNER':
                point_bounds = ((cur_v.x, cur_v.x), (cur_v.y, cur_v.y))
                correction, snapped = canvas_alignment_snap(ntree, context.region, point_bounds,
                    Vector((0, 0)), self.snap_targets, bypass=event.ctrl)
                diag_v = cur_v + correction - self.anchor_v
                proj_w = diag_v.dot(self.right_axis) * self.sign_x
                proj_h = diag_v.dot(self.up_axis) * self.sign_y

                snap_scale = ntree.snap_scale and not event.ctrl
                new_w = max(4, snap_val(proj_w, g_step, snap_scale and not snapped[0]))
                new_h = max(4, snap_val(proj_h, g_step, snap_scale and not snapped[1]))

                image_aspect = int(node.armory_type) == 1 and node.keep_aspect_ratio and not node.slice_enabled
                if event.shift or image_aspect:
                    ratio = self.aspect_ratio
                    if image_aspect:
                        img_db = get_canvas_image(node)
                        if img_db and len(img_db.size) >= 2:
                            iw, ih = img_db.size[0], img_db.size[1]
                            if iw > 0 and ih > 0:
                                ratio = iw / float(ih)
                    if new_w / ratio > new_h:
                        new_h = max(4, int(round(new_w / ratio)))
                    else:
                        new_w = max(4, int(round(new_h * ratio)))

                    ray = self.right_axis * (self.sign_x * ratio) + self.up_axis * self.sign_y
                    unit = self.anchor_v + ray
                    corner_bounds = ((unit.x, unit.x), (unit.y, unit.y))
                    fitted, aligned = canvas_snap_scale_factor(ntree, context.region, corner_bounds,
                        self.anchor_v, new_h, self.snap_targets, bypass=event.ctrl)
                    if aligned:
                        new_h, new_w = max(4, round(fitted)), max(4, round(fitted * ratio))

                new_w = clamp_canvas_size(node, 0, new_w)
                new_h = clamp_canvas_size(node, 1, new_h)
                clamped_corner_v = (
                    self.anchor_v
                    + self.right_axis * (self.sign_x * float(new_w))
                    + self.up_axis * (self.sign_y * float(new_h))
                )
                guides = _canvas_guides.get(self.region_key, ())
                _canvas_guides[self.region_key] = [
                    (i, pos, min(lo, self.anchor_v[1-i]), max(hi, self.anchor_v[1-i]))
                    for i, pos, lo, hi in guides if abs(clamped_corner_v[i] - pos) <= 1
                ]
                new_center_v = (self.anchor_v + clamped_corner_v) * 0.5

                offset = new_center_v - self.center_v
                new_center_v = Vector(transform_point(offset.x, offset.y, self.layout_center,
                    math.cos(self.parent_angle), -math.sin(self.parent_angle)))
                new_vx = new_center_v.x - new_w * 0.5
                new_vy = new_center_v.y - new_h * 0.5
                world_x = int(round(new_vx))
                world_y = int(round(ch - new_vy - new_h))

                changed |= set_canvas_transform(node, width=new_w, height=new_h)
                if image_aspect and active_layout_parent(node) is None:
                    canvas_reposition_visual_center(ntree, node, self.center_v)
                else:
                    anc_x, anc_y = node.get_anchor_origin(ntree)
                    changed |= set_canvas_transform(node, pos_x=int(world_x - anc_x), pos_y=int(world_y - anc_y))

            elif self.mode == 'ROTATE':
                cur_vec = cur_v - self.rotation_pivot
                if cur_vec.length > 1.0 and self.start_vec.length > 1.0:
                    ang_delta = self.start_vec.angle_signed(cur_vec)
                    changed |= set_canvas_transform(
                        node, rotation=snap_canvas_rotation(ntree, self.start_rot + ang_delta, event.ctrl))

            if changed or old_guides != _canvas_guides.get(self.region_key, []):
                context.region.tag_redraw()
            return {'RUNNING_MODAL'}

        elif event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'RELEASE':
            if self.mode == 'MOVE':
                _canvas_move_previews.pop(self.region_key, None)
                dx, dy = self.move_delta
                if dx or dy:
                    for target, (x, y) in self.move_positions.items():
                        set_canvas_transform(target, pos_x=x + dx, pos_y=y + dy)
            _canvas_guides.pop(self.region_key, None)
            context.area.tag_redraw()
            return {'FINISHED'}

        elif event.type in {'RIGHTMOUSE', 'ESC'}:
            if self.mode == 'MOVE':
                _canvas_move_previews.pop(self.region_key, None)
                _canvas_guides.pop(self.region_key, None)
                context.area.tag_redraw()
                return {'CANCELLED'}
            node = self.target_node
            for target, position in self.move_positions.items():
                target.pos_x, target.pos_y = position
            for key, value in self.start_stored_size.items():
                if value is None:
                    node.pop(key, None)
                else:
                    node[key] = value
            node.rotation = self.start_rot
            invalidate_canvas_geometry(ntree)
            ntree.is_dirty = self.start_dirty
            _canvas_guides.pop(self.region_key, None)
            context.area.tag_redraw()
            return {'CANCELLED'}

        return {'RUNNING_MODAL'}

# -------------------------------------------------------------------------
# 6. Hierarchical Outliner List & Asset Selection Operator
# -------------------------------------------------------------------------
_CANVAS_WEB_IMAGE_SLOTS = {'IMAGE': 'asset_image', 'BUTTON': 'button_image', 'TOOLTIP': 'tooltip_image'}
_CANVAS_WEB_IMAGE_LIMIT = 16 * 1024 * 1024


def canvas_web_image_filename(data):
    from hashlib import sha256
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        suffix = '.png'
    elif data.startswith(b"\xff\xd8\xff"):
        suffix = '.jpg'
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        suffix = '.webp'
    else:
        raise ValueError("Use a direct PNG, JPEG, or WebP image URL")
    return "canvas_web_" + sha256(data).hexdigest()[:24] + suffix


def canvas_validate_image_url(url):
    from urllib.parse import urlsplit
    if any(character.isspace() or ord(character) < 32 for character in url):
        raise ValueError("The image URL contains spaces or control characters")
    parts = urlsplit(url)
    if (parts.scheme not in {'http', 'https'} or not parts.hostname
            or parts.username is not None or parts.password is not None):
        raise ValueError("Enter a direct HTTP or HTTPS image URL")
    return url


def canvas_download_web_image(url):
    from time import monotonic
    from urllib.request import HTTPRedirectHandler, Request, build_opener

    class ImageRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            canvas_validate_image_url(newurl)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    request = Request(canvas_validate_image_url(url), headers={
        "Accept": "image/png,image/jpeg,image/webp",
        "User-Agent": "Armory Canvas Editor",
    })
    deadline = monotonic() + 25
    data = bytearray()
    with build_opener(ImageRedirect()).open(request, timeout=8) as response:
        size = response.headers.get("Content-Length")
        if size and size.isdecimal() and int(size) > _CANVAS_WEB_IMAGE_LIMIT:
            raise ValueError("The image exceeds the 16 MB limit")
        while len(data) <= _CANVAS_WEB_IMAGE_LIMIT:
            if monotonic() > deadline:
                raise TimeoutError("Image download timed out")
            chunk = response.read1(min(65536, _CANVAS_WEB_IMAGE_LIMIT + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
    if len(data) > _CANVAS_WEB_IMAGE_LIMIT:
        raise ValueError("The image exceeds the 16 MB limit")
    canvas_web_image_filename(data)
    return bytes(data)


def canvas_pack_web_image(data, url):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    name = canvas_web_image_filename(data)
    with TemporaryDirectory(prefix='armory_canvas_web_') as folder:
        path = Path(folder) / name
        path.write_bytes(data)
        image = bpy.data.images.load(str(path), check_existing=False)
        try:
            width, height = image.size
            if not width or not height or max(width, height) > 8192:
                raise ValueError("The image could not be decoded or exceeds 8192 pixels on one side")
            image.pack()
            image.filepath_raw = "//" + name
            image['_canvas_web_url'] = url
        except (OSError, RuntimeError, ValueError):
            bpy.data.images.remove(image)
            raise
    return image


def canvas_assign_web_image(node, slot, image):
    if slot == 'IMAGE':
        for key in ('_armory_imported_asset_name', '_armory_imported_display_name', '_armory_imported_asset_path'):
            node.pop(key, None)
        node["asset_path"] = ""
        node.asset_type = 'IMAGE'
        node.asset_name = os.path.basename(image.filepath)
        node.asset_image = image
        if node.keep_aspect_ratio:
            apply_image_aspect_ratio(node)
    elif slot == 'BUTTON':
        node["button_image_path"] = ""
        node.button_image = image
    else:
        node.tooltip_image = image


def draw_canvas_web_image_button(layout, node, slot):
    image = getattr(node, _CANVAS_WEB_IMAGE_SLOTS[slot])
    linked = image is not None and bool(image.get('_canvas_web_url'))
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    op = row.operator("ui_canvas.web_image", text="Web Image…" if not linked else "Web Image Link", icon='URL')
    op.node_name, op.slot = node.name, slot


class UI_OT_canvas_web_image(Operator):
    bl_idname = "ui_canvas.web_image"
    bl_label = "Web Image (Experimental)"
    bl_description = "Download a direct image URL and pack the image into the Blender file"
    bl_options = {'UNDO', 'INTERNAL'}

    node_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    slot: EnumProperty(items=[(slot, slot.title(), "") for slot in _CANVAS_WEB_IMAGE_SLOTS],
                       options={'HIDDEN', 'SKIP_SAVE'})
    url: StringProperty(name="Image URL", options={'SKIP_SAVE'})

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return {'CANCELLED'}
        image = getattr(node, _CANVAS_WEB_IMAGE_SLOTS[self.slot])
        self.url = image.get('_canvas_web_url', '') if image is not None else ''
        return context.window_manager.invoke_props_dialog(self, width=440)

    def draw(self, context):
        self.layout.prop(self, "url")
        self.layout.label(text="Direct PNG, JPEG, or WebP URL. Confirm to load or refresh.")

    def execute(self, context):
        from queue import Queue
        from threading import Thread
        tree = canvas_shortcut_tree(context)
        node = tree.nodes.get(self.node_name) if tree is not None and tree.is_editable else None
        if node is None:
            return {'CANCELLED'}
        if not getattr(bpy.app, 'online_access', True):
            self.report({'ERROR'}, "Enable Allow Online Access in Blender Preferences to load web images")
            return {'CANCELLED'}
        try:
            url = canvas_validate_image_url(self.url.strip())
        except ValueError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        self.tree_uid, self.node_pointer = tree.session_uid, node.as_pointer()
        self.original_image = getattr(node, _CANVAS_WEB_IMAGE_SLOTS[self.slot])
        self.url = url
        self.result = Queue(maxsize=1)
        self.timer = context.window_manager.event_timer_add(.15, window=context.window)
        context.window_manager.modal_handler_add(self)
        self.report({'INFO'}, "Loading web image…")

        def download(result):
            try:
                result.put((canvas_download_web_image(url), None))
            except Exception as error:
                result.put((None, str(error) or type(error).__name__))

        Thread(target=download, args=(self.result,), daemon=True).start()
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        if self.timer is not None:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None

    def modal(self, context, event):
        from queue import Empty
        if event.type == 'ESC':
            self.cancel(context)
            return {'CANCELLED'}
        # Blender timer events do not always expose their timer handle.
        # Each download polls its own result queue.
        if event.type != 'TIMER':
            return {'PASS_THROUGH'}
        try:
            data, error = self.result.get_nowait()
        except Empty:
            return {'PASS_THROUGH'}
        self.cancel(context)
        if error:
            self.report({'ERROR'}, "Web image: " + error)
            return {'CANCELLED'}
        tree = next((tree for tree in bpy.data.node_groups if tree.session_uid == self.tree_uid), None)
        node = tree.nodes.get(self.node_name) if tree is not None and tree.is_editable else None
        if (node is None or node.as_pointer() != self.node_pointer
                or getattr(node, _CANVAS_WEB_IMAGE_SLOTS[self.slot]) != self.original_image):
            self.report({'INFO'}, "The target image changed while downloading")
            return {'CANCELLED'}
        try:
            image = canvas_pack_web_image(data, self.url)
        except (OSError, ValueError, RuntimeError) as error:
            self.report({'ERROR'}, "Web image: " + str(error))
            return {'CANCELLED'}
        canvas_assign_web_image(node, self.slot, image)
        mark_tree_dirty(node, context)
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == 'NODE_EDITOR':
                    area.tag_redraw()
        self.report({'INFO'}, "Web image packed into the canvas")
        return {'FINISHED'}


class UI_OT_select_asset(Operator, ImportHelper):
    """Opens a filtered file browser showing supported image and font formats."""
    bl_idname = "ui_canvas.select_asset"
    bl_label = "Select UI Asset"
    bl_description = "Browse for a supported image or font asset file"
    bl_options = {'REGISTER', 'UNDO'}

    filter_glob: StringProperty(
        default="*.png;*.jpg;*.jpeg;*.webp;*.tga;*.bmp;*.ttf;*.otf;*.woff;*.woff2;*.ttc",
        options={'HIDDEN'},
        maxlen=255,
    )
    use_relative_path: BoolProperty(
        name="Relative Path",
        description="Store path relative to the current blend file",
        default=True,
    )

    button_background: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    tooltip_image: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    target_node: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    target_tree: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        if self.tooltip_image:
            tree = canvas_shortcut_tree(context)
            if tree is None:
                return {'CANCELLED'}
            self.target_tree = tree.name
        if self.button_background or self.tooltip_image:
            self.filter_glob = ';'.join('*' + suffix for suffix in sorted(IMAGE_EXTENSIONS))
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        if self.tooltip_image:
            tree = bpy.data.node_groups.get(self.target_tree)
            node = tree.nodes.get(self.target_node) if isinstance(tree, ArmoryCanvasTree) else None
            if node is None:
                return {'CANCELLED'}
        else:
            node = getattr(context, "node", None)
        if not isinstance(node, ArmoryCanvasNodeBase):
            ntree = _resolve_active_canvas_tree(context)
            if ntree and isinstance(ntree.nodes.active, ArmoryCanvasNodeBase):
                node = ntree.nodes.active

        if not node:
            self.report({'WARNING'}, "No active UI node found")
            return {'CANCELLED'}

        abs_path = os.path.abspath(bpy.path.abspath(self.filepath))
        ext = os.path.splitext(abs_path)[1].lower()
        if ext not in ALL_ALLOWED_EXTENSIONS:
            self.report({'ERROR'}, f"Unsupported file extension: {ext}")
            return {'CANCELLED'}

        final_path = self.filepath
        if self.use_relative_path and bpy.data.is_saved:
            final_path = canvas_blend_path(abs_path)

        if self.tooltip_image:
            if ext not in IMAGE_EXTENSIONS:
                self.report({'ERROR'}, "Choose an image for the tooltip")
                return {'CANCELLED'}
            try:
                node.tooltip_image = bpy.data.images.load(abs_path, check_existing=True)
            except RuntimeError as error:
                self.report({'ERROR'}, str(error))
                return {'CANCELLED'}
        elif self.button_background:
            if ext not in IMAGE_EXTENSIONS:
                self.report({'ERROR'}, "Choose an image for the button background")
                return {'CANCELLED'}
            node.button_image_path = final_path
        else:
            node.asset_path = final_path

        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == 'NODE_EDITOR':
                    area.tag_redraw()

        return {'FINISHED'}

_canvas_property_clipboard = []

_CANVAS_TEXT_SPACING = ('character_spacing', 'line_spacing', 'paragraph_spacing')
_CANVAS_INTERACTION_PROPERTIES = (
    'interactible', 'event_name', 'block_pointer_behind', 'mouse_filter', 'click_action', 'click_target', 'click_show_target',
    'dialog_title', 'dialog_message', 'dialog_event',
)
_CANVAS_CLICK_FIELDS = ('action', 'target', 'title', 'message', 'event')


_CANVAS_COMMON_PROPERTIES = (
    'rotation', 'visible', 'alignment', 'anchor', 'layout_margin', 'limit_child_margin', 'child_margin',
    'use_element_color', 'element_color', 'pivot', 'stretch_mode', 'width', 'height',
)
_CANVAS_TEXT_PROPERTIES = ('text_content', 'text_source', 'font_source', 'font_style', 'font_mode', 'font_size', 'asset_path', 'asset_name',
                           'custom_font_regular', 'custom_font_bold', 'custom_font_italic', 'custom_font_bold_italic')
_CANVAS_TYPE_PROPERTIES = {
    0: ('multiline',),
    1: ('asset_path', 'asset_name', 'keep_aspect_ratio'),
    2: ('use_text_override', 'use_hover_override', 'use_press_override', 'color_text', 'color_hover', 'color_press'),
    6: ('use_text_override', 'use_hover_override', 'use_press_override', 'color_text', 'color_hover', 'preview_checked'),
    7: ('radio_style', 'radio_rect_state_style', 'preview_radio_selected'),
    8: ('use_text_override', 'use_hover_override', 'use_press_override', 'color_text', 'color_hover',
        'preview_combo_items', 'preview_combo_index', 'preview_combo_open', 'use_combo_select_override', 'combo_select_color'),
    9: ('use_text_override', 'use_hover_override', 'use_press_override', 'color_text', 'color_hover', 'preview_slider_value'),
    10: ('use_text_override', 'use_hover_override', 'use_press_override', 'color_text', 'color_hover', 'preview_input_text'),
    11: ('color_hover', 'preview_input_text', 'preview_key_hover'),
    20: ('preview_input_text',),
}
for _progress_type in (18, 19):
    _CANVAS_TYPE_PROPERTIES[_progress_type] = (
        'progress_total', 'progress_at', 'use_progress_color', 'color_progress', 'strength',
    )
for _outline_type in (13, 15, 17):
    _CANVAS_TYPE_PROPERTIES[_outline_type] = ('strength',)


def canvas_property_names(node):
    kind = int(node.armory_type)
    text = _CANVAS_TEXT_PROPERTIES if kind in TEXT_CAPABLE_TYPES or canvas_has_window_title(node) else ()
    typography = ('use_local_padding', 'text_offset', 'text_vertical_align', 'text_padding_vertical') if kind in TEXT_LAYOUT_TYPES or canvas_has_window_title(node) else ()
    colors = ('use_text_override', 'use_hover_override', 'use_press_override', 'color_text') if kind in {7, 11, 18, 19, 20} or canvas_has_window_title(node) else ()
    extras = ['mask_children', 'offset_position', 'offset_rotation', 'offset_scale_xy', 'offset_visual_only', 'min_size', 'max_size', 'line_enabled', 'line_color', 'line_thickness', 'line_position']
    if kind == 0:
        extras.extend(('wrap_text', 'wrap_width'))
    if kind in {1, 2}:
        extras.extend(('slice_borders', 'slice_enabled'))
    if kind in CANVAS_DISABLED_TYPES:
        extras.append('disabled')
    extras.extend(('shadow_enabled', 'outside_text_shadow', 'shadow_offset', 'shadow_color'))
    extras.extend((*CANVAS_ADDED_UI_PROPERTIES, 'tooltip_image', 'text_background_color'))
    if kind in CANVAS_SHAPE_TYPES or kind == 3:
        extras.append('shape_fill')
    if kind in CANVAS_PREVIEW_RADIUS_TYPES or kind == 9:
        extras.extend(('corner_radius', 'corner_radii', 'use_corner_radii'))
    if kind in {9, 18}:
        extras.extend(('progress_fill_text_mode', 'progress_covered_text_color'))
    if kind == 9:
        extras.extend(('slider_style', 'slider_maximum', 'slider_show_percentage', 'slider_text_outside',
                       'use_slider_thumb_color', 'slider_thumb_color', 'use_progress_color', 'color_progress'))
    if kind == 3:
        extras.extend(('empty_outline_override', 'empty_outline_color'))
    if kind in LAYOUT_CONTAINER_TYPES:
        extras.extend(('radio_layout_mode', 'radio_spacing', 'layout_padding', 'layout_child_alignment',
                       'layout_control_size', 'layout_force_expand', 'layout_proportional',
                       'layout_reverse', 'radio_simulate', 'preview_scroll', 'grid_rows', 'grid_columns', 'layout_use_child_scale', 'scroll_axes', 'scroll_content',
                       'scroll_bar_size', 'scroll_bar_color', 'scroll_track_color'))
    if kind in {2, 6}:
        extras.extend(('control_variant', 'use_end_color', 'end_color', 'color_press'))
        if kind == 2:
            extras.append('button_image_path')
        extras.extend(('step_min', 'step_max', 'step_amount', 'step_initial') if kind == 2 else ('switch_initial',))
    if canvas_has_window_title(node):
        extras.extend(('top_bar_height', 'use_top_bar_base', 'top_bar_base'))
    if kind == 3 and node.container_ui == 'MODAL':
        extras.extend(('modal_backdrop_enabled', 'use_modal_backdrop_color', 'modal_backdrop_color'))
    extras.extend(('ignore_parent_layout', *_CANVAS_INTERACTION_PROPERTIES))
    if kind == 0:
        extras.append('dialog_role')
    if kind == 2:
        extras.extend(('header_behavior', 'popup_menu', 'panel_open'))
    if kind in {0, 20}:
        extras.extend(_CANVAS_TEXT_SPACING)
    base = text + typography + colors + _CANVAS_TYPE_PROPERTIES.get(kind, ()) + _CANVAS_COMMON_PROPERTIES + tuple(extras)
    paint = tuple(prop + suffix for prop in base if prop in CANVAS_ELEMENT_COLOR_LABELS
                  for suffix in canvas_paint_property_suffixes())
    return tuple(dict.fromkeys(base + paint))


_CANVAS_COPY_GROUPS = {
    'STYLE': frozenset(('opacity', 'mask_children', 'strength', 'corner_radius', 'slice_borders', 'slice_enabled',
                        'line_enabled', 'line_thickness', 'line_position', 'shadow_enabled', 'outside_text_shadow', 'shadow_offset',
                        'use_text_override', 'use_hover_override', 'use_press_override', 'use_combo_select_override', 'empty_outline_override', 'radio_style', 'radio_rect_state_style',
                        'progress_fill_text_mode', 'progress_covered_text_color', 'shape_fill',
                        'top_bar_height', 'use_top_bar_base', 'top_bar_base', 'modal_backdrop_enabled',
                        'use_modal_backdrop_color', 'modal_backdrop_color')),
    'TEXT': frozenset(('text_content', 'text_source', 'font_source', 'font_style', 'custom_font_regular', 'custom_font_bold', 'custom_font_italic', 'custom_font_bold_italic', 'font_mode', 'font_size', 'multiline', 'wrap_text', 'wrap_width',
                       'alignment', 'text_rotation', 'use_local_padding', 'text_offset', 'text_vertical_align',
                       'text_padding_vertical', 'preview_combo_items', *_CANVAS_TEXT_SPACING)),
    'INTERACTION': frozenset((*_CANVAS_INTERACTION_PROPERTIES, 'dialog_role', 'header_behavior', 'popup_menu', 'panel_open')),
    'ASSET': frozenset(('asset_path', 'asset_name', 'button_image_path', 'keep_aspect_ratio')),
    'POSITION': frozenset(('pos_x', 'pos_y', 'anchor', 'pivot', 'offset_position')),
    'SCALE': frozenset(('stretch_mode', 'width', 'height', 'offset_scale_xy')),
    'ROTATION': frozenset(('rotation', 'offset_rotation')),
}
_CANVAS_COPY_GROUPS['TRANSFORM'] = frozenset().union(*(_CANVAS_COPY_GROUPS[k] for k in ('POSITION', 'SCALE', 'ROTATION')))
_CANVAS_COPY_SECTIONS = (
    ("Properties", (('PROPERTIES', "Properties"), ('STYLE', "Style"), ('TEXT', "Text"), ('ASSET', "Asset"), ('INTERACTION', "Interaction"))),
    ("Position", (('POSITION', "Copy Position"), ('SCALE', "Copy Scale"),
                  ('ROTATION', "Copy Rotation"), ('TRANSFORM', "Copy Pos / Scale / Rot"))),
    ("All", (('ALL', "Full Copy"),)),
)


def canvas_clipboard_keys(node, category):
    names = ('pos_x', 'pos_y') + canvas_property_names(node)
    if category == 'ALL':
        return names
    if category == 'STYLE':
        return tuple(key for key in names if key in _CANVAS_COPY_GROUPS['STYLE'] or 'color' in key
                     or any(key == prop + suffix for prop in CANVAS_ELEMENT_COLOR_LABELS
                            for suffix in ('', *canvas_paint_property_suffixes())))
    if category == 'PROPERTIES':
        grouped = frozenset().union(*_CANVAS_COPY_GROUPS.values())
        return tuple(key for key in names if key not in grouped and 'color' not in key)
    keys = _CANVAS_COPY_GROUPS[category]
    if category == 'ASSET' and int(node.armory_type) in {1, 2}:
        keys = keys | {'use_element_color', 'element_color', 'slice_borders', 'slice_enabled'}
    return tuple(key for key in names if key in keys)


def canvas_pasted_interaction_target(tree, source_tree, name):
    if tree == source_tree and isinstance(tree.nodes.get(name), ArmoryCanvasNodeBase):
        return name
    return ""


class NODE_MT_armory_canvas_copy_properties(Menu):
    bl_idname = "NODE_MT_armory_canvas_copy_properties"
    bl_label = "Copy Properties"

    def draw(self, context):
        for heading, items in _CANVAS_COPY_SECTIONS:
            self.layout.label(text=heading)
            for category, label in items:
                self.layout.operator("node.armory_canvas_properties_clipboard", text=label).category = category
            if heading != "All":
                self.layout.separator()


class NODE_OT_armory_canvas_properties_clipboard(Operator):
    bl_idname = "node.armory_canvas_properties_clipboard"
    bl_label = "Canvas Element Properties"
    bl_options = {'UNDO'}

    action: EnumProperty(items=[('COPY', "Copy Properties", ""), ('PASTE', "Paste Properties", "")],
                         options={'SKIP_SAVE'})
    category: EnumProperty(items=[(key, label, "") for _, entries in _CANVAS_COPY_SECTIONS
                                  for key, label in entries], options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return canvas_shortcut_tree(context) is not None

    def invoke(self, context, event):
        if self.action == 'COPY' and not self.properties.is_property_set('category'):
            bpy.ops.wm.call_menu(name="NODE_MT_armory_canvas_copy_properties")
            return {'FINISHED'}
        return self.execute(context)

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        nodes = [node for node, _depth, _last in build_hierarchical_outliner_order(tree)
                 if node.select and not element_selection_locked(node)]
        if not nodes:
            self.report({'WARNING'}, "Select at least one element")
            return {'CANCELLED'}

        if self.action == 'COPY':
            _canvas_property_clipboard.clear()
            for node in nodes:
                props = {}
                for key in canvas_clipboard_keys(node, self.category):
                    value = getattr(node, key)
                    props[key] = tuple(value) if getattr(node.bl_rna.properties[key], "is_array", False) else value
                interaction = None
                if self.category in {'INTERACTION', 'ALL'}:
                    interaction = (
                        [entry.target for entry in node.click_additional_targets],
                        [(tuple(getattr(rule, field) for field in _CANVAS_CLICK_FIELDS),
                          [entry.target for entry in rule.additional_targets]) for rule in node.click_behaviors],
                    )
                _canvas_property_clipboard.append((int(node.armory_type), props, self.category, tree, interaction))
            self.report({'INFO'}, f"Copied properties from {len(nodes)} element(s)")
            return {'FINISHED'}

        count = len(_canvas_property_clipboard)
        if count not in (1, len(nodes)):
            self.report({'WARNING'}, "Copy one element or select the same number of destination elements")
            return {'CANCELLED'}
        for index, node in enumerate(nodes):
            source_type, props, category, source_tree, interaction = _canvas_property_clipboard[0 if count == 1 else index]
            dest_type = int(node.armory_type)
            for key in ('pos_x', 'pos_y') + canvas_property_names(node):
                if key not in props:
                    continue
                if key in ('asset_path', 'asset_name') and (source_type == 1) != (dest_type == 1):
                    continue
                if category == 'ASSET' and source_type != dest_type and key in {
                        'use_element_color', 'element_color', 'slice_borders', 'slice_enabled'}:
                    continue
                if key in {'width', 'height'} and not canvas_resize_axes(node)[int(key == 'height')]:
                    continue
                value = props[key]
                if key in {'click_target', 'click_show_target'}:
                    value = canvas_pasted_interaction_target(tree, source_tree, value)
                setattr(node, key, value)
            if interaction is not None:
                additional, rules = interaction
                node.click_additional_targets.clear()
                node.click_behaviors.clear()
                if tree == source_tree:
                    for name in additional:
                        if canvas_pasted_interaction_target(tree, source_tree, name):
                            node.click_additional_targets.add().target = name
                for (action, target, title, message, event), additional in rules:
                    rule = node.click_behaviors.add()
                    rule.action = action
                    rule.target = canvas_pasted_interaction_target(tree, source_tree, target)
                    rule.title, rule.message, rule.event = title, message, event
                    if tree == source_tree:
                        for name in additional:
                            if canvas_pasted_interaction_target(tree, source_tree, name):
                                rule.additional_targets.add().target = name
                mark_tree_dirty(node, context)
        if context.area:
            context.area.tag_redraw()
        self.report({'INFO'}, f"Pasted properties to {len(nodes)} element(s)")
        return {'FINISHED'}


_canvas_hierarchy_last_click = None


class NODE_OT_armory_canvas_toggle_selection(Operator):
    bl_idname = "node.armory_canvas_toggle_selection"
    bl_label = "Toggle Element Selection"
    bl_description = "Click to select or deselect, Shift-click to add or remove, Ctrl-click to deselect all, or double-click to rename"
    bl_options = {'INTERNAL'}

    node_name: StringProperty(options={'SKIP_SAVE'})
    action: EnumProperty(
        items=[('TOGGLE', "Toggle Selection", ""), ('ROW', "Select Row", ""), ('SELECT', "Select All", ""),
               ('DESELECT', "Deselect All", "")],
        default='TOGGLE', options={'SKIP_SAVE'},
    )

    def invoke(self, context, event):
        global _canvas_hierarchy_last_click
        previous = _canvas_hierarchy_last_click
        _canvas_hierarchy_last_click = None
        if self.action == 'ROW':
            if event.ctrl:
                self.action = 'DESELECT'
            elif event.shift:
                self.action = 'TOGGLE'
            else:
                tree = canvas_shortcut_tree(context)
                if tree is None:
                    return {'CANCELLED'}
                key = (tree.session_uid, context.area.as_pointer(), self.node_name)
                now = perf_counter()
                interval = context.preferences.inputs.mouse_double_click_time / 1000
                if event.value == 'DOUBLE_CLICK' or (previous and previous[0] == key
                                                      and now - previous[1] <= interval
                                                      and math.hypot(event.mouse_x - previous[2][0], event.mouse_y - previous[2][1]) <= 5):
                    _canvas_hierarchy_rename[tree.session_uid] = self.node_name
                    _canvas_hierarchy_rename_focus.add(tree.session_uid)
                    context.area.tag_redraw()
                    return {'FINISHED'}
                _canvas_hierarchy_last_click = (key, now, (event.mouse_x, event.mouse_y))
        return self.execute(context)

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        if tree is None:
            return {'CANCELLED'}
        _canvas_hierarchy_rename.pop(tree.session_uid, None)
        _canvas_hierarchy_rename_focus.discard(tree.session_uid)
        if self.action in {'TOGGLE', 'ROW'}:
            node = tree.nodes.get(self.node_name)
            if not isinstance(node, ArmoryCanvasNodeBase) or element_selection_locked(node):
                return {'CANCELLED'}
            if self.action == 'ROW' and not node.select:
                activate_canvas_node(tree, node)
            else:
                set_canvas_hierarchy_selected(node, not node.select)
        else:
            for node in get_ordered_canvas_nodes(tree):
                node.select = self.action == 'SELECT' and not element_selection_locked(node)
            if self.action == 'DESELECT':
                tree.nodes.active = None
        if tree.nodes.active is None and tree.active_element_index != -1:
            tree.active_element_index = -1
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_toggle_group_lock(Operator):
    bl_idname = "node.armory_canvas_toggle_group_lock"
    bl_label = "Lock or Unlock Element"
    bl_description = "Lock position. Shift-click a parent to lock and deselect its descendants too"
    include_parent: BoolProperty(options={'SKIP_SAVE','HIDDEN'})

    def invoke(self, context, event):
        self.include_parent = event.shift
        return self.execute(context)
    bl_options = {'UNDO'}

    node_name: StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        tree = context.space_data.node_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        node = tree.nodes.get(self.node_name)
        if not isinstance(node, ArmoryCanvasNodeBase) or locked_group_for(node):
            return {'CANCELLED'}
        if canvas_is_layer(node):
            set_canvas_group_locked(node, not (node.children_locked or node.group_locked), include_parent=True)
        elif self.include_parent or node.children_locked:
            set_canvas_group_locked(node, not node.children_locked, include_parent=True)
        else:
            node.group_locked = not node.group_locked
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_branch_restriction(Operator):
    bl_idname = "node.armory_canvas_branch_restriction"
    bl_label = "Toggle Element Restriction"
    bl_description = "Toggle this element. Shift-click to toggle the element and all its descendants"
    bl_options = {'UNDO', 'INTERNAL'}

    node_name: StringProperty(options={'SKIP_SAVE'})
    restriction: EnumProperty(items=[
        ('SELECT', "Select", "Allow element selection"),
        ('VISIBILITY', "Visibility", "Show the element"),
    ], options={'SKIP_SAVE'})
    include_descendants: BoolProperty(options={'SKIP_SAVE'})

    def invoke(self, context, event):
        self.include_descendants = event.shift
        return self.execute(context)

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if not isinstance(node, ArmoryCanvasNodeBase):
            return {'CANCELLED'}

        targets = [node]
        if self.include_descendants:
            children = canvas_hierarchy_cache(tree)['children']
            visited = {node}
            for parent in targets:
                for child in children.get(parent, ()):
                    if child not in visited:
                        visited.add(child)
                        targets.append(child)

        property_name = 'selectable' if self.restriction == 'SELECT' else 'visible'
        enabled = not all(getattr(target, property_name) for target in targets)
        for target in targets:
            if getattr(target, property_name) != enabled:
                setattr(target, property_name, enabled)
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class NODE_UL_armory_canvas_elements(UIList):
    bl_idname = "NODE_UL_armory_canvas_elements"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if not isinstance(item, ArmoryCanvasNodeBase):
            return

        hierarchy = canvas_hierarchy_cache(data)
        has_kids = node_has_children(item)

        # Reserve a separate cell for restriction icons so text and indentation
        # cannot influence the position of the icon columns.
        columns = layout.split(factor=0.72, align=True)
        columns.operator_context = 'INVOKE_DEFAULT'
        row = columns.row(align=True)
        row.alignment = 'LEFT'
        parent_of = hierarchy['parents'].get
        locked_ancestor = locked_group_for(item, parent_of)
        selection_inherited = canvas_layer_blocks_selection(item, parent_of)
        can_select = item.selectable and not selection_inherited and locked_ancestor is None

        selection = row.row(align=True)
        selection.alignment = 'LEFT'
        selection.enabled = can_select
        selection.prop(item, "hierarchy_selected", text="", toggle=True, emboss=False,
                       icon='CHECKBOX_HLT' if item.select else 'CHECKBOX_DEHLT')

        # Indent actual descendants without allocating full blank icon cells.
        ancestor = parent_of(item)
        for _ in range(hierarchy['depths'].get(item, 0)):
            if ancestor is None:
                break
            if not canvas_is_layer(ancestor, parent_of):
                row.separator(factor=0.5)
            ancestor = parent_of(ancestor)

        layer = canvas_is_layer(item, parent_of)
        if has_kids or layer:
            disclosure = row.row(align=True)
            disclosure.scale_x = 1
            if has_kids:
                exp_icon = 'DISCLOSURE_TRI_DOWN' if item.outliner_expanded else 'DISCLOSURE_TRI_RIGHT'
                disclosure.prop(item, "outliner_expanded", text="",
                                icon='RENDERLAYERS' if layer else exp_icon, emboss=False)
            else:
                disclosure.label(text="", icon='RENDERLAYERS')

        name = row.row(align=True)
        name.alignment = 'LEFT'
        name.enabled = can_select
        if can_select and _canvas_hierarchy_rename.get(data.session_uid) == item.name:
            if data.session_uid in _canvas_hierarchy_rename_focus:
                name.activate_init = True
                _canvas_hierarchy_rename_focus.discard(data.session_uid)
            name.prop(item, "hierarchy_name", text="")
        else:
            select_row = name.operator("node.armory_canvas_toggle_selection",
                                       text=item.element_name, emboss=False)
            select_row.node_name, select_row.action = item.name, 'ROW'

        restriction_column = columns.column(align=True)
        controls = restriction_column.row(align=True)
        controls.alignment = 'RIGHT'
        lock_row = controls.row(align=True)
        lock_row.enabled = locked_ancestor is None
        lock_row.prop(item, "hierarchy_locked", text="", toggle=True, emboss=False,
                      icon='LOCKED' if item.hierarchy_locked else 'UNLOCKED')

        visibility = controls.row(align=True)
        row_select = visibility.row(align=True)
        select_icon = 'RESTRICT_SELECT_OFF' if can_select else 'RESTRICT_SELECT_ON'
        eye_icon = 'HIDE_OFF' if item.is_effectively_visible(parent_of) else 'HIDE_ON'
        if layer or has_kids:
            select_op = row_select.operator("node.armory_canvas_branch_restriction",
                                            text="", icon=select_icon, emboss=False)
            select_op.node_name, select_op.restriction = item.name, 'SELECT'
            visible_op = visibility.operator("node.armory_canvas_branch_restriction",
                                             text="", icon=eye_icon, emboss=False)
            visible_op.node_name, visible_op.restriction = item.name, 'VISIBILITY'
        else:
            row_select.prop(item, "selectable", text="", icon=select_icon, emboss=False)
            visibility.prop(item, "visible", text="", icon=eye_icon, emboss=False)

    def filter_items(self, context, data, propname):
        nodes = list(getattr(data, propname))
        hierarchy = canvas_hierarchy_cache(data)
        node_to_rank = hierarchy['ranks']
        parents = hierarchy['parents']
        collapsed = {}
        filter_name = self.filter_name.lower()
        for node, _, _ in hierarchy['hierarchy']:
            parent = parents.get(node)
            collapsed[node] = parent in collapsed and (collapsed[parent] or not parent.outliner_expanded)

        flt_flags = []
        flt_neworder = []
        next_rank = len(node_to_rank)

        for node in nodes:
            if isinstance(node, ArmoryCanvasNodeBase):
                if collapsed.get(node, False) or not canvas_hierarchy_matches(data, hierarchy, node):
                    flt_flags.append(0)
                elif filter_name and filter_name not in node.element_name.lower():
                    flt_flags.append(0)
                else:
                    flt_flags.append(self.bitflag_filter_item)
            else:
                flt_flags.append(0)

            if node in node_to_rank:
                flt_neworder.append(node_to_rank[node])
            else:
                flt_neworder.append(next_rank)
                next_rank += 1

        return flt_flags, flt_neworder

def fit_canvas_stretch(node):
    if active_layout_parent(node) is not None:
        return
    axes = STRETCH_VALUES[node.stretch_mode]
    for bit, axis, offset in ((1, 'width', 'pos_x'), (2, 'height', 'pos_y')):
        if axes & bit:
            node['_stretch_' + axis] = 0
            setattr(node, offset, 0)
    mark_tree_dirty(node, None)


class NODE_OT_armory_canvas_fit_stretch(Operator):
    bl_idname = "node.armory_canvas_fit_stretch"
    bl_label = "Reset Stretch Insets"
    bl_description = "Clear the position and size offsets on stretched axes"
    bl_options = {'UNDO'}

    def execute(self, context):
        node = getattr(context, "canvas_element", None) or context.space_data.edit_tree.nodes.active
        if not isinstance(node, ArmoryCanvasNodeBase) or node.stretch_mode == 'NONE' or element_selection_locked(node):
            return {'CANCELLED'}
        fit_canvas_stretch(node)
        context.area.tag_redraw()
        return {'FINISHED'}


def canvas_apply_anchor_preset(node, column, row, set_pivot=False, set_position=False):
    tree = node.id_data
    position = node.get_world_pos(tree)
    stretch = ('NONE', 'WIDTH', 'HEIGHT', 'BOTH')[(column == 3) + 2 * (row == 3)]
    column, row = (1 if column == 3 else column), (1 if row == 3 else row)
    node.anchor = str(row * 3 + column)
    node.stretch_mode = stretch
    if set_pivot:
        node.pivot = (column / 2, 1 - row / 2)
    if set_position:
        node.pos_x = node.pos_y = 0
        if stretch != 'NONE':
            fit_canvas_stretch(node)
    else:
        x, y = node.get_anchor_origin(tree)
        node.pos_x, node.pos_y = position[0] - x, position[1] - y


class NODE_OT_armory_canvas_anchor_preset(Operator):
    bl_idname = "node.armory_canvas_anchor_preset"
    bl_label = "Apply Anchor Preset"
    bl_description = "Set anchors and stretch. Shift also sets pivot. Alt also aligns position"
    bl_options = {'UNDO'}

    column: IntProperty(min=0, max=3)
    row: IntProperty(min=0, max=3)
    set_pivot: BoolProperty(options={'SKIP_SAVE'})
    set_position: BoolProperty(options={'SKIP_SAVE'})

    def invoke(self, context, event):
        self.set_pivot, self.set_position = event.shift, event.alt
        return self.execute(context)

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        node = getattr(context, "canvas_element", None) or (tree.nodes.active if tree else None)
        if (not isinstance(node, ArmoryCanvasNodeBase) or node.id_data != tree
                or element_selection_locked(node) or active_layout_parent(node) is not None):
            return {'CANCELLED'}
        if canvas_position_locked(node):
            return {'CANCELLED'}
        canvas_apply_anchor_preset(node, self.column, self.row, self.set_pivot, self.set_position)
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_PT_armory_canvas_anchor_presets(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_label = "Anchor Presets"
    bl_ui_units_x = 20

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and isinstance(tree.nodes.active, ArmoryCanvasNodeBase)

    def draw(self, context):
        tree = canvas_shortcut_tree(context)
        node = getattr(context, "canvas_element", None) or tree.nodes.active
        layout = self.layout
        layout.context_pointer_set("canvas_element", node)
        layout.operator_context = 'INVOKE_DEFAULT'
        layout.enabled = not element_selection_locked(node)
        grid = layout.column(align=True)
        grid.enabled = active_layout_parent(node) is None
        grid.label(text="Shift to set pivot · Alt to align position")
        matrix = grid.grid_flow(row_major=True, columns=5, even_columns=True,
                                even_rows=True, align=True)
        for label in ("", "Left", "Center", "Right", "Stretch"):
            cell = matrix.row()
            cell.alignment = 'CENTER'
            cell.label(text=label)
        for y, label in enumerate(("Top", "Middle", "Bottom", "Stretch")):
            matrix.label(text=label)
            for x in range(4):
                mode = ('NONE', 'WIDTH', 'HEIGHT', 'BOTH')[(x == 3) + 2 * (y == 3)]
                anchor = (1 if y == 3 else y) * 3 + (1 if x == 3 else x)
                glyph = {'NONE': '•', 'WIDTH': '↔', 'HEIGHT': '↕', 'BOTH': '⤢'}[mode]
                cell = matrix.row()
                cell.scale_y = 1.25
                op = cell.operator("node.armory_canvas_anchor_preset", text=glyph,
                    depress=node.anchor == str(anchor) and node.stretch_mode == mode)
                op.column, op.row = x, y
        grid.separator()
        grid.prop(node, "anchor")
        grid.prop(node, "stretch_mode")
        grid.operator_menu_enum("node.armory_canvas_align_element", "placement", text="Align Position")
        draw_canvas_pair(layout, node, "pivot", "Pivot", ("X", "Y"))


class NODE_OT_armory_canvas_align_element(Operator):
    bl_idname = "node.armory_canvas_align_element"
    bl_label = "Align Element"
    bl_description = "Place the element in its parent or canvas without changing its anchor"
    bl_options = {'UNDO'}

    placement: EnumProperty(name="Align", items=CANVAS_ANCHOR_ITEMS + [
        ('WIDTH', "SWidth", "Fill the parent or canvas width and keep following it"),
        ('HEIGHT', "SHeight", "Fill the parent or canvas height and keep following it"),
        ('BOTH', "SBoth", "Fill both dimensions of the parent or canvas"),
    ])

    def execute(self, context):
        tree = context.space_data.node_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        node = getattr(context, "canvas_element", None) or tree.nodes.active
        if not isinstance(node, ArmoryCanvasNodeBase) or node.id_data != tree or element_selection_locked(node):
            return {'CANCELLED'}
        if self.placement in STRETCH_VALUES:
            node.stretch_mode = self.placement
            fit_canvas_stretch(node)
            context.area.tag_redraw()
            return {'FINISHED'}
        anchor_x, anchor_y = node.get_anchor_origin(tree)
        x, y = node.get_anchor_origin(tree, anchor=self.placement)
        node.pos_x, node.pos_y = x - anchor_x, y - anchor_y
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_move_element(Operator):
    bl_idname = "node.armory_canvas_move_element"
    bl_label = "Move Canvas Element"
    bl_description = "Reorder elements within their parent hierarchy"
    bl_options = {'REGISTER', 'UNDO'}

    direction: EnumProperty(
        items=[('UP', "Up", ""), ('DOWN', "Down", ""),
               ('BACK', "Send to Back", ""), ('FRONT', "Bring to Front", "")],
        default='UP'
    )

    @classmethod
    def poll(cls, context):
        return canvas_shortcut_tree(context) is not None

    def execute(self, context):
        ntree = canvas_shortcut_tree(context)
        if ntree is None:
            return {'CANCELLED'}

        target_node = ntree.nodes.active
        if not isinstance(target_node, ArmoryCanvasNodeBase):
            if 0 <= ntree.active_element_index < len(ntree.nodes):
                cand = ntree.nodes[ntree.active_element_index]
                if isinstance(cand, ArmoryCanvasNodeBase):
                    target_node = cand
        if not isinstance(target_node, ArmoryCanvasNodeBase):
            return {'CANCELLED'}

        parent = get_parent_node(target_node)
        ordered = sorted(get_ordered_canvas_nodes(ntree), key=lambda n: (n.z_order, n.name))
        siblings = [node for node in ordered if get_parent_node(node) == parent]

        if target_node not in siblings:
            return {'CANCELLED'}

        sib_idx = siblings.index(target_node)
        target_sib_idx = {
            'UP': sib_idx - 1, 'DOWN': sib_idx + 1,
            'FRONT': 0, 'BACK': len(siblings) - 1,
        }[self.direction]

        if target_sib_idx == sib_idx or not (0 <= target_sib_idx < len(siblings)):
            return {'CANCELLED'}

        swap_node = siblings[target_sib_idx]
        first, second = ordered.index(target_node), ordered.index(swap_node)
        if self.direction in {'FRONT', 'BACK'}:
            ordered.insert(second, ordered.pop(first))
        else:
            ordered[first], ordered[second] = ordered[second], ordered[first]
        for rank, node in enumerate(ordered):
            if node.z_order != rank:
                node.z_order = rank
        ntree.is_dirty = True
        sync_active_element_index(ntree, target_node)

        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}

def draw_canvas_text_field(layout, node, multiline):
    row = layout.row(align=True)
    field = row.row(align=True)
    field.enabled = not multiline or node.text_source is None
    field.prop(node, "multiline_text" if multiline else "text_content", text="Text")
    if multiline:
        row.operator("node.armory_canvas_edit_label", text="", icon='TEXT').target = node.name
        layout.prop(node, "text_source")
        if node.text_source is None:
            layout.label(text="Use - followed by a space for a new line")


class NODE_OT_armory_canvas_edit_label(Operator):
    bl_idname = "node.armory_canvas_edit_label"
    bl_label = "Edit Canvas Label"
    bl_options = {'UNDO', 'INTERNAL'}

    rename: BoolProperty(default=False, options={'SKIP_SAVE'})
    target: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    value: StringProperty(name="Text", options={'SKIP_SAVE'})
    source: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    multiline: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        if tree is None or tree.as_pointer() in _canvas_simulations:
            return {'PASS_THROUGH'}
        node = tree.nodes.get(self.target) if self.target else tree.nodes.active
        if not isinstance(node, ArmoryCanvasNodeBase) or element_selection_locked(node):
            return {'PASS_THROUGH'}
        if not self.rename and int(node.armory_type) not in TEXT_CAPABLE_TYPES and not canvas_has_window_title(node):
            return {'PASS_THROUGH'}
        self.target = node.name
        self.multiline = not self.rename and (node.armory_type == '20' or node.multiline or node.wrap_text)
        self.source = node.text_source.name if self.multiline and node.text_source else ''
        self.value = node.element_name if self.rename else canvas_element_text(node)
        if self.multiline and not hasattr(bpy.types.UILayout, "textbox"):
            self.value = encode_canvas_multiline(self.value)
        return context.window_manager.invoke_props_dialog(self, width=400)

    def draw(self, context):
        if getattr(self, "multiline", False) and hasattr(self.layout, "textbox"):
            self.layout.textbox(self, "value", initial_visible_lines=8)
        else:
            self.layout.prop(self, "value", text="Name" if self.rename else "Text")
            if self.multiline:
                self.layout.label(text="Use - followed by a space for a new line")

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        node = tree.nodes.get(self.target) if tree else None
        if node is None or element_selection_locked(node):
            return {'CANCELLED'}
        if self.rename:
            node.element_name = self.value
        else:
            value = (decode_canvas_multiline(self.value)
                     if self.multiline and not hasattr(bpy.types.UILayout, "textbox")
                     else normalize_text_lines(self.value))
            if self.source and node.text_source and self.source == node.text_source.name:
                node.text_source.from_string(value)
                mark_tree_dirty(node, context)
            else:
                node.text_content = value
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


def canvas_shortcut_tree(context):
    space = getattr(context, "space_data", None)
    tree = getattr(space, "edit_tree", None)
    if tree is None:
        tree = getattr(space, "node_tree", None)
    return tree if isinstance(tree, ArmoryCanvasTree) else None


def snap_canvas_rotation(tree, angle, bypass=False):
    if not tree.snap_rotation or bypass:
        return angle
    step = math.radians(tree.rotation_snap_degrees)
    return round(angle / step) * step


class NODE_OT_armory_canvas_element_popup(Operator):
    bl_idname = "node.armory_canvas_element_popup"
    bl_label = "Element Properties"

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and isinstance(tree.nodes.active, ArmoryCanvasNodeBase)

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=380)

    def draw(self, context):
        tree = canvas_shortcut_tree(context)
        if tree is not None and isinstance(tree.nodes.active, ArmoryCanvasNodeBase):
            tree.nodes.active.draw_element_properties(context, self.layout, compact_popup=True)

    def execute(self, context):
        return {'FINISHED'}


class NODE_MT_armory_canvas_parent(Menu):
    bl_idname = "NODE_MT_armory_canvas_parent"
    bl_label = "Parent Elements"

    def draw(self, context):
        self.layout.operator("node.armory_canvas_parent_selected", text="Parent Objects").keep_transform = False
        self.layout.operator("node.armory_canvas_parent_selected", text="Parent (Keep Transform)").keep_transform = True
        self.layout.operator("node.armory_canvas_group_selected", icon='NEWFOLDER')
        self.layout.operator("node.armory_canvas_unparent", text="Unparent").all_selected = True


class NODE_OT_armory_canvas_parent_menu(Operator):
    bl_idname = "node.armory_canvas_parent_menu"
    bl_label = "Parent Elements"

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        if tree is None or not canvas_selected_nodes(tree):
            return {'PASS_THROUGH'}
        return bpy.ops.wm.call_menu(name=NODE_MT_armory_canvas_parent.bl_idname)


class NODE_OT_armory_canvas_duplicate_hierarchy(Operator):
    bl_idname = "node.armory_canvas_duplicate_hierarchy"
    bl_label = "Duplicate Element Hierarchy"
    bl_options = {'UNDO'}

    include_children: BoolProperty(default=True, options={'SKIP_SAVE'})
    allow_layers: BoolProperty(default=False, options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and tree.as_pointer() not in _canvas_simulations

    def invoke(self, context, event):
        return self.execute(context)

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        if tree is None:
            return {'PASS_THROUGH'}
        selected = [node for node in canvas_selected_nodes(tree) if self.allow_layers or not canvas_is_layer(node)]
        if not selected:
            return {'CANCELLED'}

        active = tree.nodes.active
        children = {}
        ordered = get_ordered_canvas_nodes(tree)
        for node in ordered:
            children.setdefault(get_parent_node(node), []).append(node)
        included = set()
        pending = selected.copy()
        while pending:
            node = pending.pop()
            if node not in included:
                included.add(node)
                if self.include_children:
                    pending.extend(children.get(node, ()))

        copies = {}
        next_z_order = max((node.z_order for node in ordered), default=-1) + 1
        for index, node in enumerate(n for n in ordered if n in included):
            duplicate = tree.nodes.new(node.bl_idname)
            for prop in ArmoryCanvasNodeBase.__annotations__:
                if prop not in {'stretch_mode', 'width', 'height', 'locked_image_width', 'locked_image_height', 'z_order', 'hierarchy_name',
                                'hierarchy_selected', 'hierarchy_locked', 'tab_visibility_selector', 'multiline_text',
                                'click_behaviors', 'click_additional_targets'}:
                    value = getattr(node, prop)
                    rna = node.bl_rna.properties[prop]
                    setattr(duplicate, prop, tuple(value) if getattr(rna, 'is_array', False) else value)
            for key in ('width', 'height', '_stretch_mode', '_stretch_width', '_stretch_height',
                        '_armory_imported_asset_path',
                        '_armory_imported_asset_name', '_armory_imported_display_name'):
                if key in node:
                    duplicate[key] = node[key]
            set_canvas_node_box_location(duplicate, canvas_node_box_location(node) + Vector((36, -36)))
            duplicate.z_order = next_z_order + index
            copies[node] = duplicate

        # Rebuild links before restoring responsive sizes, since reparenting can
        # recalculate stretch offsets.
        def copy_additional_targets(source, destination):
            for entry in source:
                target = copies.get(tree.nodes.get(entry.target))
                destination.add().target = target.name if target is not None else entry.target

        for node, duplicate in copies.items():
            copy_additional_targets(node.click_additional_targets, duplicate.click_additional_targets)
            target = copies.get(tree.nodes.get(node.click_target))
            if target is not None:
                duplicate.click_target = target.name
            shown = copies.get(tree.nodes.get(node.click_show_target))
            if shown is not None:
                duplicate.click_show_target = shown.name
            for behavior in node.click_behaviors:
                entry = duplicate.click_behaviors.add()
                entry.action = behavior.action
                target = copies.get(tree.nodes.get(behavior.target))
                entry.target = target.name if target is not None else behavior.target
                entry.title, entry.message, entry.event = behavior.title, behavior.message, behavior.event
                copy_additional_targets(behavior.additional_targets, entry.additional_targets)
            tab = copies.get(tree.nodes.get(node.visible_with_tab))
            if tab is not None:
                duplicate.visible_with_tab = tab.name
            parent = get_parent_node(node)
            if parent is not None:
                set_node_parent(tree, duplicate, copies.get(parent, parent) if self.include_children else parent)
            for key in ('width', 'height', '_stretch_width', '_stretch_height'):
                if key in node:
                    duplicate[key] = node[key]
                elif key in duplicate:
                    del duplicate[key]
            if (not self.include_children or parent not in copies) and not canvas_is_layer(duplicate) and active_layout_parent(duplicate) is None:
                duplicate.pos_x += 20
                duplicate.pos_y += 20

        normalize_z_orders(tree)
        activate_canvas_node(tree, copies.get(active, copies[selected[-1]]))
        for node in selected:
            if not element_selection_locked(copies[node]):
                copies[node].select = True
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_transform_selected(Operator):
    bl_idname = "node.armory_canvas_transform_selected"
    bl_label = "Transform Canvas Elements"
    bl_options = {'UNDO'}

    operation: EnumProperty(items=[('MOVE', "Move", ""), ('ROTATE', "Rotate", ""), ('SCALE', "Scale", "")])

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        if tree is None or not tree.show_canvas_overlay:
            return {'PASS_THROUGH'}
        selection = [node for node in canvas_selected_nodes(tree) if node.is_effectively_visible()]
        self.states = {}
        for node in selection:
            if canvas_is_layer(node):
                continue
            if any(is_ancestor_of(parent, node) for parent in selection if parent != node):
                continue
            if self.operation == 'MOVE' and (canvas_position_locked(node) or active_layout_parent(node) is not None):
                continue
            if self.operation == 'SCALE' and not any(canvas_resize_axes(node)):
                continue
            wx, wy = node.get_world_pos(tree)
            self.states[node] = (node.pos_x, node.pos_y, node.rotation, node.width, node.height,
                                 wx, wy, {key: node.get(key) for key in
                                          ('width', 'height', '_stretch_width', '_stretch_height')})
        if not self.states:
            return {'PASS_THROUGH'}
        self.start_dirty = tree.is_dirty
        self.axis = None
        self.region_key = context.region.as_pointer()
        self.start_bounds = canvas_union_bounds([canvas_bounds(get_element_corners_view(node, tree)[0])
                                                 for node in self.states])
        self.snap_targets = canvas_snap_targets(tree, self.states) if self.operation in {'MOVE', 'SCALE'} and tree.smart_snap else ()
        self.start = Vector(context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y))
        self.pivot = sum((Vector((wx + w / 2, canvas_view_top(tree) - wy - h / 2))
                          for _, _, _, w, h, wx, wy, _ in self.states.values()), Vector((0, 0))) / len(self.states)
        if self.operation == 'SCALE' and len(self.states) > 1:
            self.pivot = Vector(tuple((low + high) * .5 for low, high in self.start_bounds))
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        tree = canvas_shortcut_tree(context)
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            for node, (px, py, rotation, _, _, _, _, stored) in self.states.items():
                node.pos_x, node.pos_y, node.rotation = px, py, rotation
                for key, value in stored.items():
                    if value is not None:
                        node[key] = value
                    elif key in node:
                        del node[key]
            if tree is not None:
                invalidate_canvas_geometry(tree)
                tree.is_dirty = self.start_dirty
            _canvas_guides.pop(self.region_key, None)
            context.area.tag_redraw()
            return {'CANCELLED'}
        if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            _canvas_guides.pop(self.region_key, None)
            context.area.tag_redraw()
            return {'FINISHED'}
        if event.type in {'X', 'Y'} and event.value == 'PRESS':
            self.axis = None if self.axis == event.type else event.type
        elif event.type != 'MOUSEMOVE':
            return {'RUNNING_MODAL'}

        mouse = Vector(context.region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y))
        delta = mouse - self.start
        if self.axis == 'X':
            delta.y = 0
        elif self.axis == 'Y':
            delta.x = 0
        start_vec = self.start - self.pivot
        current_vec = start_vec + delta
        angle = start_vec.angle_signed(current_vec, 0.0) if start_vec.length > 1 else -delta.x * .01
        factor = current_vec.length / start_vec.length if start_vec.length > 1 else 1 + (delta.x + delta.y) * .01
        if self.axis:
            index = 0 if self.axis == 'X' else 1
            if self.operation == 'SCALE':
                component = start_vec[index]
                factor = 1 + delta[index] / (component if abs(component) >= 1 else 100)
            elif self.operation == 'ROTATE':
                angle = -delta[index] * .01
        factor = max(.01, factor)
        scale_snapped = False
        old_guides = _canvas_guides.get(self.region_key, [])
        changed = False
        if self.operation == 'SCALE':
            factor, scale_snapped = canvas_snap_scale_factor(tree, context.region, self.start_bounds,
                self.pivot, factor, self.snap_targets, self.axis, event.ctrl)
        sx, sy = (1 if self.axis == 'Y' else factor), (1 if self.axis == 'X' else factor)
        if self.operation == 'ROTATE':
            start_rotation = next(iter(self.states.values()))[2] if len(self.states) == 1 else 0.0
            angle = snap_canvas_rotation(tree, start_rotation + angle, event.ctrl) - start_rotation
        if self.operation == 'MOVE':
            delta, snapped = canvas_alignment_snap(tree, context.region, self.start_bounds, delta,
                                                   self.snap_targets, axis=self.axis, bypass=event.ctrl)
            snap = tree.snap_to_grid and not event.ctrl
            first_x, first_y = next(iter(self.states.values()))[:2]
            dx = snap_val(first_x + delta.x, canvas_grid_snap_step(tree), snap and not snapped[0]) - first_x
            dy = snap_val(first_y - delta.y, canvas_grid_snap_step(tree), snap and not snapped[1]) - first_y
            for node, (px, py, *_) in self.states.items():
                changed |= set_canvas_transform(node, pos_x=px + (0 if self.axis == 'Y' else dx),
                                                pos_y=py + (0 if self.axis == 'X' else dy))
        else:
            for node, (px, py, rotation, w, h, wx, wy, _) in self.states.items():
                if self.operation == 'ROTATE':
                    changed |= set_canvas_transform(node, rotation=rotation + angle)
                    if len(self.states) > 1 and active_layout_parent(node) is None:
                        cx, cy = wx + w / 2, wy + h / 2
                        pivot_y = canvas_view_top(tree) - self.pivot.y
                        dx, dy = cx - self.pivot.x, cy - pivot_y
                        cos_a, sin_a = math.cos(angle), math.sin(angle)
                        ax, ay = node.get_anchor_origin(tree)
                        changed |= set_canvas_transform(
                            node, pos_x=round(self.pivot.x + dx * cos_a - dy * sin_a - w / 2 - ax),
                            pos_y=round(pivot_y + dx * sin_a + dy * cos_a - h / 2 - ay))
                    continue
                snap_scale = tree.snap_scale and not event.ctrl and not scale_snapped
                width = max(1, snap_val(w * sx, canvas_grid_snap_step(tree), snap_scale)) if self.axis != 'Y' else w
                height = max(1, snap_val(h * sy, canvas_grid_snap_step(tree), snap_scale)) if self.axis != 'X' else h
                editable_width, editable_height = canvas_resize_axes(node)
                if editable_width:
                    changed |= set_canvas_transform(node, width=width)
                if editable_height:
                    changed |= set_canvas_transform(node, height=height)
                if active_layout_parent(node) is None:
                    cx, cy = wx + w / 2, wy + h / 2
                    pivot_y = canvas_view_top(tree) - self.pivot.y
                    ax, ay = node.get_anchor_origin(tree)
                    changed |= set_canvas_transform(
                        node, pos_x=round(self.pivot.x + (cx - self.pivot.x) * sx - node.width / 2 - ax),
                        pos_y=round(pivot_y + (cy - pivot_y) * sy - node.height / 2 - ay))
        if changed or old_guides != _canvas_guides.get(self.region_key, []):
            context.region.tag_redraw()
        return {'RUNNING_MODAL'}


def canvas_group_selection(tree):
    selected = {node for node in canvas_selected_nodes(tree) if not canvas_is_layer(node)}
    roots = []
    for node in canvas_paint_order(tree):
        if node not in selected:
            continue
        ancestor = get_parent_node(node)
        while ancestor is not None and ancestor not in selected:
            ancestor = get_parent_node(ancestor)
        if ancestor is None:
            roots.append(node)
    if not roots:
        return None

    parent = get_parent_node(roots[0])
    while parent is not None and not all(is_ancestor_of(parent, node) for node in roots):
        parent = get_parent_node(parent)

    top = canvas_view_top(tree)
    parent_angle = 0.0
    if parent is not None and not canvas_is_layer(parent):
        _, parent_angle = canvas_element_pose(parent, tree)
        world_pivot = Vector(canvas_pivot_view(parent, tree))
        px, py = parent.get_world_pos(tree)
        raw_pivot = Vector((px + parent.width * parent.pivot[0],
                            top - py - parent.height * (1 - parent.pivot[1])))

    def parent_space(point):
        if parent is None or canvas_is_layer(parent):
            return Vector(point)
        delta = Vector(point) - world_pivot
        return Vector(transform_point(*delta, raw_pivot, math.cos(parent_angle), -math.sin(parent_angle)))

    # Selected descendants contribute to the bounds but keep their existing links.
    corners = [parent_space(point) for node in selected
               for point in get_element_corners_view(node, tree)[0]]
    (x0, x1), (y0, y1) = canvas_bounds(corners)
    left, right = math.floor(x0 + 1e-5), math.ceil(x1 - 1e-5)
    bottom, upper = math.floor(y0 + 1e-5), math.ceil(y1 - 1e-5)

    states = []
    for node in roots:
        center, angle = canvas_element_pose(node, tree)
        width, height = node.width, node.height
        local_angle = angle - parent_angle
        pivot_offset = Vector(((node.pivot[0] - .5) * width,
                               (node.pivot[1] - .5) * height))
        raw_center = (parent_space(center) - pivot_offset
                      + Vector(transform_point(*pivot_offset, Vector((0, 0)),
                                               math.cos(local_angle), math.sin(local_angle))))
        states.append((node, width, height, -local_angle,
                       raw_center.x - width / 2, top - raw_center.y - height / 2))

    group = tree.nodes.new(ArmoryCanvasEmptyNode.bl_idname)
    group.element_name = "Group"
    group.anchor = '0'
    group.z_order = min(node.z_order for node in roots)
    set_canvas_node_box_location(group, canvas_node_box_location(roots[0]) + Vector((-220, 0)))
    if parent is not None:
        set_node_parent(tree, group, parent)
        group.ignore_parent_layout = active_layout_parent(group) is not None
    group.width, group.height = max(1, right - left), max(1, upper - bottom)
    ax, ay = group.get_anchor_origin(tree)
    group.pos_x, group.pos_y = left - ax, round(top - upper - ay)
    for node, width, height, rotation, x, y in states:
        set_node_parent(tree, node, group)
        node.width, node.height = width, height
        node.rotation = rotation
        old_x, old_y = node.get_world_pos(tree)
        node.pos_x += round(x - old_x)
        node.pos_y += round(y - old_y)

    group.outliner_expanded = True
    activate_canvas_node(tree, group, reveal=True)
    mark_tree_dirty(tree, None)
    return group


class NODE_OT_armory_canvas_group_selected(Operator):
    bl_idname = "node.armory_canvas_group_selected"
    bl_label = "Group Selected in Empty"
    bl_description = "Create an Empty group fitted to the selected canvas elements and keep their visual positions"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and any(not canvas_is_layer(node) for node in canvas_selected_nodes(tree))

    def execute(self, context):
        if canvas_group_selection(canvas_shortcut_tree(context)) is None:
            return {'CANCELLED'}
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_parent_selected(Operator):
    bl_idname = "node.armory_canvas_parent_selected"
    bl_label = "Parent Selected to Active"
    bl_description = "Make the active element the parent of the other selected elements"
    bl_options = {'REGISTER', 'UNDO'}

    keep_transform: BoolProperty(name="Keep Visual Position", default=True)

    def execute(self, context):
        ntree = canvas_shortcut_tree(context)
        if ntree is None:
            return {'CANCELLED'}

        active = ntree.nodes.active
        if not isinstance(active, ArmoryCanvasNodeBase) or not active.select or element_selection_locked(active):
            self.report({'WARNING'}, "Select a target parent node first")
            return {'CANCELLED'}

        selected_children = [
            n for n in ntree.nodes
            if isinstance(n, ArmoryCanvasNodeBase) and n.select and n != active and not canvas_is_layer(n) and not element_selection_locked(n)
        ]
        if not selected_children:
            self.report({'WARNING'}, "Select one or more child nodes")
            return {'CANCELLED'}

        if any(is_ancestor_of(child, active) for child in selected_children):
            self.report({'WARNING'}, "Deselect ancestors of the active element before parenting")
            return {'CANCELLED'}

        positions = {child: (child.get_world_pos(ntree), child.width, child.height)
                     for child in selected_children} if self.keep_transform else {}
        for child in selected_children:
            if get_parent_node(child) == active:
                continue
            if not set_node_parent(ntree, child, active):
                continue
            if self.keep_transform:
                (old_wx, old_wy), old_w, old_h = positions[child]
                if active_layout_parent(child) is not None:
                    child.ignore_parent_layout = True
                child.width, child.height = old_w, old_h
                anc_x, anc_y = child.get_anchor_origin(ntree)
                child.pos_x = int(old_wx - anc_x)
                child.pos_y = int(old_wy - anc_y)

        active.outliner_expanded = True
        ntree.is_dirty = True
        sync_active_element_index(ntree, active)
        context.area.tag_redraw()
        self.report({'INFO'}, f"Parented {len(selected_children)} element(s) to {active.element_name}")
        return {'FINISHED'}

class NODE_OT_armory_canvas_unparent(Operator):
    bl_idname = "node.armory_canvas_unparent"
    bl_label = "Clear Parent"
    bl_description = "Clear the parent. In the Hierarchy, click to move up one level or Shift-click to move to the canvas root"
    bl_options = {'REGISTER', 'UNDO'}

    all_selected: BoolProperty(default=False, options={'SKIP_SAVE'})
    one_level: BoolProperty(name="Move Up One Level", default=False, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        if event.shift:
            self.one_level = False
        return self.execute(context)

    def execute(self, context):
        ntree = context.space_data.edit_tree
        if not isinstance(ntree, ArmoryCanvasTree):
            return {'CANCELLED'}
        active = ntree.nodes.active
        candidates = canvas_selected_nodes(ntree) if self.all_selected else [active]
        candidates = set(candidates)
        states = []
        for node in canvas_paint_order(ntree):
            if node not in candidates:
                continue
            parent = get_parent_node(node)
            if parent is not None:
                destination = get_parent_node(parent) if self.one_level else None
                states.append((node, destination, node.get_world_pos(ntree), node.width, node.height))
        if not states:
            return {'CANCELLED'}
        for node, destination, (x, y), width, height in states:
            if not set_node_parent(ntree, node, destination):
                continue
            if active_layout_parent(node) is not None:
                node.ignore_parent_layout = True
            node.width, node.height = width, height
            ax, ay = node.get_anchor_origin(ntree)
            node.pos_x, node.pos_y = x - ax, y - ay
        ntree.is_dirty = True
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_add_element(Operator):
    bl_idname = "node.armory_canvas_add_element"
    bl_label = "Add Canvas Element"
    bl_description = "Add an Armory Canvas UI element node"
    bl_options = {'REGISTER', 'UNDO'}

    node_type: StringProperty(default='ArmoryCanvasFilledRectNode', options={'SKIP_SAVE'})
    preset: EnumProperty(items=[('DEFAULT', "Default", ""), ('STEPPER', "Numeric Stepper", ""),
                                ('SWITCH', "Toggle Switch", ""), ('SCROLL', "Scroll View", ""),
                                ('LAYER', "Layer", ""), ('GUIDE', "Guide Layer", ""), ('TABS', "Tab Group", ""), ('TAB', "Tab", ""),
                                ('PANEL', "Collapsible Panel", ""), ('DIVIDER', "Divider", ""),
                                ('WINDOW', "Floating Window", ""), ('MODAL', "Modal Dialog", ""),
                                ('POPUP', "Popup Menu", ""), ('LIST', "Selectable List", ""), ('SPLIT', "Split Panel", "")],
                         default='DEFAULT', options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        ntree = canvas_shortcut_tree(context)
        if not ntree:
            self.report({'ERROR'}, "No active Armory Canvas tree")
            return {'CANCELLED'}

        if self.preset in {'LAYER', 'GUIDE'}:
            node = ntree.nodes.new(type='ArmoryCanvasEmptyNode')
            node.element_name = "Guide" if self.preset == 'GUIDE' else "Layer"
            node.canvas_layer = True
            node.guide_layer = self.preset == 'GUIDE'
        elif self.preset == 'STEPPER':
            node = ntree.nodes.new(type='ArmoryCanvasButtonNode')
            node.element_name = "Numeric Stepper"
            node.control_variant = 'STEPPER'
            node.step_initial = 42
        elif self.preset == 'SWITCH':
            node = ntree.nodes.new(type='ArmoryCanvasCheckNode')
            node.element_name = "Toggle Switch"
            node.control_variant = 'SWITCH'
            node.switch_initial = True
        elif self.preset in {'WINDOW', 'MODAL', 'LIST', 'SPLIT', 'POPUP'}:
            if self.preset == 'POPUP':
                node = ntree.nodes.new(type='ArmoryCanvasButtonNode')
                node.element_name = "Popup Menu"
                node.text_content = node.element_name
                node.popup_menu = True
                node.panel_open = False
            else:
                node = ntree.nodes.new(type='ArmoryCanvasEmptyNode')
                node.element_name = {'WINDOW': "Floating Window", 'MODAL': "Modal Dialog",
                                     'LIST': "Selectable List", 'SPLIT': "Split Panel"}[self.preset]
                node.container_ui = self.preset
                if canvas_has_window_title(node):
                    node.text_content = node.element_name
                node.width, node.height = 320, 200
                node.shape_fill = True
                if self.preset in {'LIST', 'SPLIT'}:
                    node.radio_layout_mode = 'VERTICAL' if self.preset == 'LIST' else 'HORIZONTAL'
                if self.preset == 'LIST':
                    node.scroll_axes = (False, True)
                    node.layout_control_size = (True, False)
                if self.preset == 'SPLIT':
                    node.layout_weighted = True
                    node.layout_control_size = (True, True)
                    node.radio_spacing = 8
        elif self.preset in {'TABS', 'TAB', 'PANEL', 'DIVIDER'}:
            node_type = {'TABS': 'ArmoryCanvasEmptyNode', 'TAB': 'ArmoryCanvasButtonNode',
                         'PANEL': 'ArmoryCanvasButtonNode', 'DIVIDER': 'ArmoryCanvasRectNode'}[self.preset]
            node = ntree.nodes.new(type=node_type)
            node.element_name = {'TABS': "Tab Group", 'TAB': "Tab",
                                 'PANEL': "Collapsible Panel", 'DIVIDER': "Divider"}[self.preset]
            if self.preset == 'TABS':
                node.tab_group = True
                node.radio_layout_mode = 'HORIZONTAL'
                node.layout_weighted = True
            elif self.preset == 'DIVIDER':
                node.shape_fill = True
                node.height = 4
            else:
                node.header_behavior = self.preset
                if self.preset == 'PANEL':
                    node.text_content = node.element_name
        elif self.preset == 'SCROLL':
            node = ntree.nodes.new(type='ArmoryCanvasEmptyNode')
            node.element_name = "Scroll View"
            node.scroll_axes = (True, True)
            node.width, node.height = 240, 130
            node.scroll_content = (430, 370)
            node.scroll_bar_size = (14, 14)
        else:
            node = ntree.nodes.new(type=self.node_type)
        layer = canvas_artboard_edit_layer(ntree)
        if layer is not None and self.preset not in {'LAYER', 'GUIDE'} and set_node_parent(ntree, node, layer):
            activate_canvas_node(ntree, node, reveal=True)
            invalidate_canvas_hierarchy(ntree)
        count = len([n for n in ntree.nodes if isinstance(n, ArmoryCanvasNodeBase)])
        set_canvas_node_box_location(node, (canvas_preview_size(ntree)[0] + 500.0,
                                            canvas_view_top(ntree) - (count - 1) * 60.0))

        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}

# -------------------------------------------------------------------------
# 7. Import / Export Operators & Panels
# -------------------------------------------------------------------------
def _resolve_active_canvas_tree(context):
    space = getattr(context, "space_data", None)
    if space and getattr(space, "node_tree", None):
        if space.node_tree.bl_idname == 'ArmoryCanvasTreeType':
            return space.node_tree
    for ng in bpy.data.node_groups:
        if ng.bl_idname == 'ArmoryCanvasTreeType':
            return ng
    return None

class NODE_OT_import_armory_canvas(Operator):
    bl_idname = "node.import_armory_canvas"
    bl_label = "Load"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(subtype="FILE_PATH", default="")
    filter_glob: StringProperty(default="*.json;*.files", options={'HIDDEN'})

    def execute(self, context):
        tree = _resolve_active_canvas_tree(context)
        if not tree:
            tree = bpy.data.node_groups.new(name="ArmoryCanvas", type='ArmoryCanvasTreeType')
            if context.space_data and context.space_data.type == 'NODE_EDITOR':
                context.space_data.node_tree = tree

        if not self.filepath:
            return {'CANCELLED'}

        abs_path = os.path.abspath(bpy.path.abspath(self.filepath))
        if abs_path.endswith(".files"):
            json_cand = os.path.splitext(abs_path)[0]
            if os.path.isfile(json_cand):
                abs_path = json_cand

        count = import_canvas_json_to_tree(tree, abs_path)
        tree.export_filepath = canvas_blend_path(abs_path)
        if context.area:
            context.area.tag_redraw()
        self.report({'INFO'}, f"Loaded {count} elements and assets.")
        return {'FINISHED'}

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

class NODE_OT_export_armory_canvas(Operator):
    bl_idname = "node.export_armory_canvas"
    bl_label = "Export"
    bl_options = {'REGISTER'}

    filepath: StringProperty(subtype="FILE_PATH", default="")
    filter_glob: StringProperty(default="*.json", options={'HIDDEN'})
    force_dialog: BoolProperty(default=False, options={'SKIP_SAVE'})
    force_delay: BoolProperty(default=False, options={'SKIP_SAVE'})
    strict: BoolProperty(name="Require Valid Canvas", default=False, options={'SKIP_SAVE'})

    def execute(self, context):
        tree = _resolve_active_canvas_tree(context)
        if not tree:
            return {'CANCELLED'}

        raw_path = self.filepath or tree.export_filepath
        issues = []
        try:
            out_path = export_canvas_tree_to_json(tree, raw_path, strict=self.strict, issues_out=issues)
        except (OSError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if issues:
            self.report({'WARNING'}, f"{len(issues)} validation issue(s). {issues[0]}. Full list in the console.")
        tree.export_filepath = canvas_blend_path(out_path)
        if context.area:
            context.area.tag_redraw()
        if not issues:
            self.report({'INFO'}, f"Saved canvas and .files archive to {out_path}")
        return {'FINISHED'}

    def invoke(self, context, event):
        tree = _resolve_active_canvas_tree(context)
        if not tree:
            return {'CANCELLED'}
        if tree.export_filepath and not self.force_dialog:
            self.filepath = tree.export_filepath
            return self.execute(context)
        self.filepath = f"{tree.canvas_name or tree.name}.json"
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

ELEMENT_GROUPS = {
    "ARMORY_MT_add_containers": ("Layout", 'OUTLINER_OB_GROUP_INSTANCE', (
        ("Layer", None, 'LAYER'), ("Guide Layer", None, 'GUIDE'), ("Group", ArmoryCanvasEmptyNode, 'DEFAULT'),
        ("Scroll View", None, 'SCROLL'), ("Selectable List", None, 'LIST'), ("Split Panel", None, 'SPLIT'),
    )),
    "ARMORY_MT_add_windows": ("Windows & Navigation", 'WINDOW', (
        ("Floating Window", None, 'WINDOW'), ("Modal Dialog", None, 'MODAL'),
        ("Popup Menu", None, 'POPUP'), ("Collapsible Panel", None, 'PANEL'),
        ("Tab Group", None, 'TABS'), ("Tab", None, 'TAB'),
    )),
    "ARMORY_MT_add_buttons": ("Buttons & Toggles", 'CHECKBOX_HLT', (
        ("Button", ArmoryCanvasButtonNode, 'DEFAULT'), ("Checkbox", ArmoryCanvasCheckNode, 'DEFAULT'),
        ("Radio Button", ArmoryCanvasRadioNode, 'DEFAULT'), ("Toggle Switch", None, 'SWITCH'),
    )),
    "ARMORY_MT_add_inputs": ("Input Fields & Ranges", 'GREASEPENCIL', (
        ("Text Field", ArmoryCanvasTextInputNode, 'DEFAULT'), ("Text Area", ArmoryCanvasTextAreaNode, 'DEFAULT'),
        ("Key Capture", ArmoryCanvasKeyInputNode, 'DEFAULT'), ("Dropdown", ArmoryCanvasComboBoxNode, 'DEFAULT'),
        ("Slider", ArmoryCanvasSliderNode, 'DEFAULT'), ("Numeric Stepper", None, 'STEPPER'),
    )),
    "ARMORY_MT_add_display": ("Text & Images", 'IMAGE_DATA', (
        ("Text", ArmoryCanvasTextNode, 'DEFAULT'), ("Image", ArmoryCanvasImageNode, 'DEFAULT'),
    )),
    "ARMORY_MT_add_progress": ("Progress Indicators", 'STATUSBAR', (
        ("Progress Bar", ArmoryCanvasProgressNode, 'DEFAULT'),
        ("Circular Progress", ArmoryCanvasCProgressNode, 'DEFAULT'),
    )),
    "ARMORY_MT_add_shapes": ("Shapes & Dividers", 'MESH_PLANE', (
        ("Rectangle", ArmoryCanvasRectNode, 'DEFAULT'), ("Circle", ArmoryCanvasCircleNode, 'DEFAULT'),
        ("Triangle", ArmoryCanvasTriangleNode, 'DEFAULT'), ("Divider", None, 'DIVIDER'),
    )),
}


def draw_canvas_element_category(layout, menu_idname):
    for label, cls, preset in ELEMENT_GROUPS[menu_idname][2]:
        operator = layout.operator("node.armory_canvas_add_element", text=label)
        operator.preset = preset
        if cls is not None:
            operator.node_type = cls.bl_idname


class ArmoryCanvasAddMenu:
    def draw(self, context):
        draw_canvas_element_category(self.layout, self.bl_idname)


class ARMORY_MT_add_containers(ArmoryCanvasAddMenu, Menu):
    bl_idname = "ARMORY_MT_add_containers"
    bl_label = ELEMENT_GROUPS[bl_idname][0]


class ARMORY_MT_add_windows(ArmoryCanvasAddMenu, Menu):
    bl_idname = "ARMORY_MT_add_windows"
    bl_label = ELEMENT_GROUPS[bl_idname][0]


class ARMORY_MT_add_buttons(ArmoryCanvasAddMenu, Menu):
    bl_idname = "ARMORY_MT_add_buttons"
    bl_label = ELEMENT_GROUPS[bl_idname][0]


class ARMORY_MT_add_inputs(ArmoryCanvasAddMenu, Menu):
    bl_idname = "ARMORY_MT_add_inputs"
    bl_label = ELEMENT_GROUPS[bl_idname][0]


class ARMORY_MT_add_display(ArmoryCanvasAddMenu, Menu):
    bl_idname = "ARMORY_MT_add_display"
    bl_label = ELEMENT_GROUPS[bl_idname][0]


class ARMORY_MT_add_progress(ArmoryCanvasAddMenu, Menu):
    bl_idname = "ARMORY_MT_add_progress"
    bl_label = ELEMENT_GROUPS[bl_idname][0]


class ARMORY_MT_add_shapes(ArmoryCanvasAddMenu, Menu):
    bl_idname = "ARMORY_MT_add_shapes"
    bl_label = ELEMENT_GROUPS[bl_idname][0]


def draw_builtin_subpanel(layout, idname, label, icon='NONE', default_closed=False):
    header, body = layout.panel(idname, default_closed=default_closed)
    if icon != 'NONE':
        header.label(text=label, icon=icon)
    else:
        header.label(text=label)
    return body

class ArmoryCanvasSidebarPanelBase(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Armory Canvas'

    @classmethod
    def poll(cls, context):
        space = getattr(context, "space_data", None)
        return bool(space and space.tree_type == 'ArmoryCanvasTreeType')

    @staticmethod
    def get_tree_or_warn(context, layout):
        ntree = getattr(context.space_data, "node_tree", None)
        if not ntree:
            layout.label(text="Create or select an Armory Canvas tree", icon='INFO')
            return None
        return ntree

class NODE_PT_armory_canvas_add_elements(ArmoryCanvasSidebarPanelBase):
    bl_label = "Element"
    bl_idname = "NODE_PT_armory_canvas_add_elements"
    bl_order = 0
    bl_options = {'DEFAULT_CLOSED'}
    def draw(self, context):
        layout = self.layout
        ntree = self.get_tree_or_warn(context, layout)
        if not ntree:
            return
        for menu_idname, (label, icon, _) in ELEMENT_GROUPS.items():
            body = draw_builtin_subpanel(layout, f"{menu_idname}_sub", label, icon=icon, default_closed=False)
            if body:
                draw_canvas_element_category(body.column(align=True), menu_idname)

def apply_canvas_preview_resolution(context, tree, session, width, height, rotated):
    session['resolution'] = (height, width) if rotated else (width, height)
    session['resolution_rotated'] = rotated
    for key in ('hover', 'pressed', 'tooltip'):
        session[key] = ''
    session['resolution_changed'] = True
    invalidate_canvas_geometry(tree)
    bpy.ops.node.armory_canvas_frame()
    context.area.tag_redraw()


class NODE_OT_armory_canvas_preview_resolution(Operator):
    bl_idname = "node.armory_canvas_preview_resolution"
    bl_label = "Preview Resolution"
    bl_description = "Rotate the preview or cycle through its saved quick resolutions"
    bl_options = {'INTERNAL'}

    action: EnumProperty(items=[('ROTATE', "Rotate Canvas", ""),
                               ('PREV', "Previous Quick Resolution", ""),
                               ('NEXT', "Next Quick Resolution", "")])

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        session = _canvas_simulations.get(tree.as_pointer()) if tree is not None else None
        if session is None:
            return {'CANCELLED'}
        if self.action == 'ROTATE':
            width, height = session['resolution']
            rotated = session['resolution_rotated']
            if rotated:
                width, height = height, width
            apply_canvas_preview_resolution(context, tree, session, width, height, not rotated)
        else:
            presets = tree.canvas_quick_presets
            if not presets:
                return {'CANCELLED'}
            index = session['preset_index']
            if index < 0:
                index = -1 if self.action == 'NEXT' else 0
            index = (index + (1 if self.action == 'NEXT' else -1)) % len(presets)
            session['preset_index'] = index
            preset = presets[index]
            apply_canvas_preview_resolution(context, tree, session, preset.width, preset.height, preset.rotated)
        return {'FINISHED'}


class NODE_OT_armory_canvas_apply_size(Operator):
    bl_idname = "node.armory_canvas_apply_size"
    bl_label = "Apply Canvas Size"
    bl_options = {'UNDO'}

    width: IntProperty(default=1024, min=64)
    height: IntProperty(default=1024, min=64)

    def execute(self, context):
        tree = context.space_data.edit_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        session = _canvas_simulations.get(tree.as_pointer())
        if session is not None:
            session['preset_index'] = -1
            apply_canvas_preview_resolution(context, tree, session, self.width, self.height, False)
            return {'FINISHED'}
        tree.canvas_width, tree.canvas_height = self.width, self.height
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_custom_size(Operator):
    bl_idname = "node.armory_canvas_custom_size"
    bl_label = "Custom Canvas Size"
    bl_options = {'UNDO'}

    width: IntProperty(name="Width", min=64)
    height: IntProperty(name="Height", min=64)

    def invoke(self, context, event):
        tree = context.space_data.edit_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        self.width, self.height = canvas_preview_resolution(tree)
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        tree = context.space_data.edit_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        session = _canvas_simulations.get(tree.as_pointer())
        if session is not None:
            session['preset_index'] = -1
            apply_canvas_preview_resolution(context, tree, session, self.width, self.height, False)
            return {'FINISHED'}
        tree.canvas_width, tree.canvas_height = self.width, self.height
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_save_size(Operator):
    bl_idname = "node.armory_canvas_save_size"
    bl_label = "Save Canvas Size Preset"
    bl_options = {'UNDO'}

    preset_name: StringProperty(name="Name")

    def invoke(self, context, event):
        tree = context.space_data.edit_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        self.preset_name = f"{tree.canvas_width} × {tree.canvas_height}"
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        tree = context.space_data.edit_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        name = self.preset_name.strip()
        if not name or name.casefold() in {item[0].casefold() for item in CANVAS_SIZE_PRESETS}:
            self.report({'ERROR'}, "Enter a unique name for the preset")
            return {'CANCELLED'}
        if any(preset.name.casefold() == name.casefold() for preset in tree.canvas_size_presets):
            self.report({'ERROR'}, "A preset with that name already exists")
            return {'CANCELLED'}
        preset = tree.canvas_size_presets.add()
        preset.name = name
        preset.width, preset.height = tree.canvas_width, tree.canvas_height
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_open_preset_folder(Operator):
    bl_idname = "node.armory_canvas_open_preset_folder"
    bl_label = "Open Presets Folder"

    def execute(self, context):
        try:
            path = canvas_preset_file(create=True)
            try:
                with open(path, 'x', encoding='utf-8') as stream:
                    stream.write("[]\n")
            except FileExistsError:
                pass
        except OSError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return bpy.ops.wm.path_open(filepath=os.path.dirname(path))


def reset_canvas_preset_page(operator, context):
    operator.page = 1


class NODE_OT_armory_canvas_size_picker(Operator):
    bl_idname = "node.armory_canvas_size_picker"
    bl_label = "Size Presets"

    category: EnumProperty(
        name="Device",
        items=[(category, category, "") for category in CANVAS_PRESET_CATEGORIES],
        update=reset_canvas_preset_page,
    )
    search: StringProperty(name="Search", options={'TEXTEDIT_UPDATE'}, update=reset_canvas_preset_page)
    page: IntProperty(name="Page", default=1, min=1)

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=780)

    def execute(self, context):
        return {'FINISHED'}

    def draw(self, context):
        tree = context.space_data.edit_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return
        layout = self.layout
        local = [(preset.name, preset.width, preset.height) for preset in tree.canvas_size_presets]
        reserved = {name.casefold() for name, _, _ in (*CANVAS_SIZE_PRESETS, *local)}
        external, invalid = read_external_canvas_presets(reserved)
        presets = [
            (name, width, height, canvas_preset_category(width, height))
            for name, width, height in (*CANVAS_SIZE_PRESETS, *local) if width and height
        ]
        presets.extend(external)

        layout.prop(self, "category", expand=True)
        layout.prop(self, "search", icon='VIEWZOOM')
        query = self.search.strip().casefold()
        entries = [(name, width, height) for name, width, height, category in presets
                   if category == self.category and query in f"{name} {width} × {height}".casefold()]
        column_count = 2 if self.category == 'Mobile' else 1
        rows_per_column = 10
        page_size = column_count * rows_per_column
        page_count = max(1, (len(entries) + page_size - 1) // page_size)
        page = min(self.page, page_count)
        if page_count > 1:
            row = layout.row(align=True)
            row.prop(self, "page")
            row.label(text=f"{page_count} pages")
        first = (page - 1) * page_size
        visible = entries[first:first + page_size]
        if not visible:
            layout.label(text="No matching resolutions")

        columns = layout.row()
        for i in range(column_count):
            column = columns.column(align=True)
            for name, width, height in visible[i * rows_per_column:(i + 1) * rows_per_column]:
                item = column.operator("node.armory_canvas_apply_size", text=f"{name} · {width} × {height}")
                item.width, item.height = width, height

        layout.separator()
        row = layout.row(align=True)
        row.operator("node.armory_canvas_custom_size", text="Custom")
        row.operator("node.armory_canvas_open_preset_folder", icon='FILE_FOLDER')
        if invalid:
            layout.label(text="Check resolution_presets.json for errors or duplicate names", icon='ERROR')


class NODE_OT_armory_canvas_quick_preset(Operator):
    bl_idname = "node.armory_canvas_quick_preset"
    bl_label = "Canvas Quick Preset"
    bl_options = {'INTERNAL', 'UNDO'}

    action: EnumProperty(items=[
        ('ADD', "Save Current Resolution", ""), ('REMOVE', "Delete Selected Resolution", ""),
        ('PREV', "Previous Resolution", ""), ('NEXT', "Next Resolution", ""),
        ('APPLY', "Apply Selected Resolution", ""),
    ])

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and tree.is_editable

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        presets = tree.canvas_quick_presets
        count = len(presets)
        index = tree.canvas_quick_preset_index
        if self.action == 'ADD':
            if count >= 3:
                return {'CANCELLED'}
            preset = presets.add()
            preset.width, preset.height = tree.canvas_width, tree.canvas_height
            preset.rotated = tree.canvas_resolution_rotated
            tree.canvas_quick_preset_index = count
        elif not count:
            return {'CANCELLED'}
        elif self.action == 'REMOVE':
            if not 0 <= index < count:
                return {'CANCELLED'}
            presets.remove(index)
            tree.canvas_quick_preset_index = min(index, len(presets) - 1)
        else:
            if self.action in {'NEXT', 'PREV'}:
                index = (index + (1 if self.action == 'NEXT' else -1)) % count
            if not 0 <= index < count:
                return {'CANCELLED'}
            preset = presets[index]
            session = _canvas_simulations.get(tree.as_pointer())
            if session is not None:
                session['preset_index'] = index
                apply_canvas_preview_resolution(context, tree, session, preset.width, preset.height, preset.rotated)
                return {'FINISHED'}
            tree.canvas_quick_preset_index = index
            tree.canvas_width, tree.canvas_height = preset.width, preset.height
            tree.canvas_resolution_rotated = preset.rotated
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


def draw_canvas_quick_presets(layout, tree):
    presets = tree.canvas_quick_presets
    index = tree.canvas_quick_preset_index
    count = len(presets)
    layout.label(text=f"Quick Resolutions ({count}/3)")
    row = layout.row(align=True)
    previous = row.row(align=True)
    previous.enabled = count > 1
    previous.operator("node.armory_canvas_quick_preset", text="", icon='TRIA_LEFT').action = 'PREV'
    if 0 <= index < count:
        preset = presets[index]
        width, height = (preset.height, preset.width) if preset.rotated else (preset.width, preset.height)
        row.operator("node.armory_canvas_quick_preset", text=f"{width} × {height}").action = 'APPLY'
    else:
        row.label(text="No quick resolutions")
    following = row.row(align=True)
    following.enabled = count > 1
    following.operator("node.armory_canvas_quick_preset", text="", icon='TRIA_RIGHT').action = 'NEXT'
    add = row.row(align=True)
    add.enabled = count < 3
    add.operator("node.armory_canvas_quick_preset", text="", icon='ADD').action = 'ADD'
    remove = row.row(align=True)
    remove.enabled = 0 <= index < count
    remove.operator("node.armory_canvas_quick_preset", text="", icon='REMOVE').action = 'REMOVE'


def draw_canvas_settings(layout, ntree):
    layout.prop(ntree, "canvas_name")
    layout.prop(ntree, "theme_name")
    row = layout.row(align=True)
    row.prop(ntree, "canvas_width")
    row.prop(ntree, "canvas_height")
    row.prop(ntree, "canvas_resolution_rotated", text="", icon='FILE_REFRESH', toggle=True)
    row = layout.row(align=True)
    row.prop(ntree, "canvas_resolution_scale", slider=True)
    row.prop(ntree, "apply_resolution_scale_to_armory", text="Armory", toggle=True)
    width, height = canvas_preview_size(ntree)
    layout.label(text=f"Viewport Resolution  {width} × {height}")
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    row.operator("node.armory_canvas_size_picker", text="Size Presets")
    row.operator("node.armory_canvas_save_size", text="Save Preset", icon='ADD')
    draw_canvas_quick_presets(layout, ntree)
    responsive = layout.box()
    responsive.label(text="Responsive Layout (Width ÷ Height)")
    row = responsive.row(align=True)
    row.prop(ntree, "responsive_portrait_max")
    row.prop(ntree, "responsive_landscape_min")
    active = canvas_responsive_orientation(ntree) or 'base'
    responsive.label(text=f"Active Layout: {active.title()}")
    for prop, label in _CANVAS_VIEW_COLOR_LABELS.items():
        layout.prop(ntree, prop, text=label)
    layout.prop(ntree, "canvas_visible")



class NODE_PT_armory_canvas_settings(ArmoryCanvasSidebarPanelBase):
    bl_label = "Canvas"
    bl_idname = "NODE_PT_armory_canvas_settings"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return ArmoryCanvasSidebarPanelBase.poll(context) and bool(getattr(context.space_data, "node_tree", None))

    def draw(self, context):
        draw_canvas_settings(self.layout, context.space_data.node_tree)


class NODE_PT_armory_canvas_settings_popup(CanvasHeaderPopover, Panel):
    bl_label = "Canvas"

    def draw(self, context):
        draw_canvas_settings(self.layout, canvas_shortcut_tree(context))


class NODE_OT_armory_theme_font_open(Operator, ImportHelper):
    bl_idname = "node.armory_canvas_theme_font_open"
    bl_label = "Open Theme Font"
    bl_options = {'INTERNAL', 'UNDO'}

    filter_glob: StringProperty(default="*.ttf;*.otf;*.woff;*.woff2;*.ttc", options={'HIDDEN'})
    font_slot: EnumProperty(items=[(prop, label, "") for prop, _, label in CANVAS_THEME_FONTS] +
        [('custom_font_' + suffix, suffix, "") for suffix in CANVAS_FONT_STYLE_SUFFIX.values()])
    node_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    tree_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        if tree is None:
            return {'CANCELLED'}
        self.tree_name = tree.name
        return ImportHelper.invoke(self, context, event)

    def execute(self, context):
        tree = bpy.data.node_groups.get(self.tree_name) if self.tree_name else canvas_shortcut_tree(context)
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        path = bpy.path.abspath(self.filepath)
        try:
            font = bpy.data.fonts.load(path, check_existing=True)
        except RuntimeError as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        owner = tree.nodes.get(self.node_name) if self.font_slot.startswith('custom_') else tree
        if owner is None:
            return {'CANCELLED'}
        if owner != tree:
            canvas_pack_theme_font(font)
        setattr(owner, self.font_slot, font)
        if canvas_blf_load_datablock(font) is None:
            self.report({'WARNING'}, "Blender loaded the font, but the Canvas preview could not render it")
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == 'NODE_EDITOR':
                    area.tag_redraw()
        return {'FINISHED'}


def draw_canvas_theme_font(layout, tree, prop, label):
    row = layout.row(align=True)
    row.label(text=label)
    row.template_ID(tree, prop)
    pick = row.operator('node.armory_canvas_theme_font_open', text='', icon='FILEBROWSER')
    pick.font_slot = prop
    if isinstance(tree, ArmoryCanvasNodeBase):
        pick.node_name = tree.name


class NODE_OT_armory_theme_action(Operator):
    bl_idname = 'node.armory_canvas_theme_action'
    bl_label = 'Manage Zui Theme'
    bl_options = {'REGISTER', 'UNDO'}
    action: EnumProperty(items=[(a,a,'') for a in ('LOAD','SAVE','NEW','COPY','DELETE','PREV','NEXT','APPLY','RENAME')])

    def execute(self, context):
        tree = context.space_data.node_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        path = canvas_theme_path(tree)
        try:
            if self.action == 'LOAD':
                if not theme_import_file(tree, path):
                    self.report({'WARNING'}, 'No _themes.json found: ' + path)
                    return {'CANCELLED'}
            elif self.action == 'SAVE':
                os.makedirs(os.path.dirname(path), exist_ok=True)
                _canvas_atomic_write(path, json.dumps(canvas_theme_list(tree), indent=2, ensure_ascii=False) + '\n')
                self.report({'INFO'}, 'Saved ' + path)
            else:
                themes = canvas_theme_list(tree)
                index = next((i for i,t in enumerate(themes) if t.get('NAME') == tree.theme_name), 0)
                if self.action in {'PREV','NEXT'}:
                    index = (index + (-1 if self.action == 'PREV' else 1)) % len(themes)
                elif self.action in {'NEW','COPY'}:
                    base = dict(DEFAULT_LIGHT_THEME[0]) if self.action == 'NEW' else dict(themes[index])
                    stem = 'New Theme' if self.action == 'NEW' else str(base.get('NAME','Theme')) + ' Copy'
                    name = stem
                    n = 1
                    while any(t.get('NAME') == name for t in themes):
                        name = f'{stem}.{n:03d}'
                        n += 1
                    base['NAME'] = name
                    themes.append(base)
                    index = len(themes)-1
                elif self.action == 'DELETE':
                    if len(themes) <= 1:
                        self.report({'WARNING'}, 'Keep at least one theme')
                        return {'CANCELLED'}
                    themes.pop(index)
                    index = min(index, len(themes)-1)
                elif self.action == 'RENAME':
                    name = tree.theme_edit_name.strip()
                    if not name or any(i != index and t.get('NAME') == name for i,t in enumerate(themes)):
                        self.report({'WARNING'}, 'Theme name empty or already exists')
                        return {'CANCELLED'}
                    old_name = themes[index].get('NAME')
                    themes[index]['NAME'] = name
                    for node in get_ordered_canvas_nodes(tree):
                        if node.button_theme_variant == old_name:
                            node.button_theme_variant = name
                tree.theme_json = json.dumps(themes, ensure_ascii=False)
                tree.theme_name = str(themes[index].get('NAME', 'Default Light'))
                theme_load_fields(tree)
            tree.is_dirty = True
            return {'FINISHED'}
        except (OSError, ValueError, TypeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

class NODE_PT_armory_canvas_themes(ArmoryCanvasSidebarPanelBase):
    bl_label = 'Theme'
    bl_idname = 'NODE_PT_armory_canvas_themes'
    bl_order = 1
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        tree = context.space_data.node_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return
        row = layout.row(align=True)
        row.operator('node.armory_canvas_theme_action', text='', icon='TRIA_LEFT').action='PREV'
        row.label(text=tree.theme_name)
        row.operator('node.armory_canvas_theme_action', text='', icon='TRIA_RIGHT').action='NEXT'
        row = layout.row(align=True)
        for action, label in [('NEW','Add'),('COPY','Copy'),('DELETE','Delete')]:
            row.operator('node.armory_canvas_theme_action', text=label).action=action
        row = layout.row(align=True)
        row.prop(tree, 'theme_edit_name', text='Name')
        row.operator('node.armory_canvas_theme_action', text='', icon='CHECKMARK').action='RENAME'
        row = layout.row(align=True)
        row.operator('node.armory_canvas_theme_action', text='Load').action='LOAD'
        row.operator('node.armory_canvas_theme_action', text='Save').action='SAVE'
        layout.label(text='Text')
        draw_canvas_theme_font(layout, tree, 'theme_font_regular', 'Regular')
        variants = draw_builtin_subpanel(layout, 'canvas_theme_font_variants', 'Font Variants', default_closed=True)
        if variants is not None:
            for prop, _, label in CANVAS_THEME_FONTS[1:]:
                draw_canvas_theme_font(variants, tree, prop, label)
        layout.prop(tree, 'theme_font_size', text='FONT_SIZE')
        layout.prop(tree, 'theme_text_offset', text='TEXT_OFFSET')
        layout.prop(tree, 'theme_text_col', text='TEXT_COL')
        layout.label(text='Buttons and Controls')
        for key, label in (
            ('BUTTON_COL', 'Button / Window Title'), ('BUTTON_TEXT_COL', 'Button / Window Title Text'),
            ('BUTTON_HOVER_COL', 'Button Hover'), ('BUTTON_PRESSED_COL', 'Button Press'),
            ('ACCENT_COL', 'Control Accent'), ('ACCENT_HOVER_COL', 'Control Hover'),
            ('ACCENT_SELECT_COL', 'Selection / Active Control'),
        ):
            layout.prop(tree, 'theme_'+key.lower(), text=label)
        layout.prop(tree, 'theme_disabled_col', text='Disabled Color')
        layout.prop(tree, 'theme_disabled_text_col', text='Disabled Text')
        layout.label(text='Windows, Panels and Fields')
        for key, label in (
            ('WINDOW_BG_COL', 'Window / Modal Background'), ('PANEL_BG_COL', 'Panel / List / Field Background'),
            ('SEPARATOR_COL', 'Divider / Control Outline'), ('HIGHLIGHT_COL', 'Slider / Progress Highlight'),
            ('CONTEXT_COL', 'Context Color'), ('LABEL_COL', 'Label Color'),
        ):
            layout.prop(tree, 'theme_'+key.lower(), text=label)

class NODE_PT_armory_canvas_theme_popup(Panel):
    bl_label = 'Theme'
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'HEADER'

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return bool(tree is not None and context.region is not None and context.region.type == 'WINDOW'
                    and tree.as_pointer() not in _canvas_simulations)

    draw = NODE_PT_armory_canvas_themes.draw


# Blender retains pointers to strings returned by dynamic enum callbacks.
_canvas_interaction_target_items = []
_CLEAR_INTERACTION_TARGET = "CLEAR_TARGET"


def canvas_interaction_target_items(tree):
    nodes = [node for node in get_ordered_canvas_nodes(tree) if canvas_guide_layer(node) is None]
    labels = []
    for node in nodes:
        name = node.element_name or node.bl_label
        ancestors = []
        visited = {node}
        parent = get_parent_node(node)
        while parent is not None and parent not in visited:
            visited.add(parent)
            ancestors.append(parent.element_name or parent.bl_label)
            parent = get_parent_node(parent)
        path = " / ".join(reversed(ancestors)) or "Canvas"
        labels.append((name, path, node))

    labels.sort(key=lambda entry: (entry[0].casefold(), entry[1].casefold(), entry[2].name))
    counts = {}
    for name, path, _ in labels:
        counts[name, path] = counts.get((name, path), 0) + 1

    items = [(_CLEAR_INTERACTION_TARGET, "Clear Target", "Remove the assigned target", 0)]
    for number, (name, path, node) in enumerate(labels, start=1):
        label = f"{name} · {path}"
        if counts[name, path] > 1:
            label = f"{label} [{node.name}]"
        items.append(("NODE:" + node.name, label, "", number))
    return items


def canvas_interaction_target_storage(source, index):
    if index == -1:
        return source, "click_target", source.click_additional_targets
    behavior = source.click_behaviors[index]
    return behavior, "target", behavior.additional_targets


def draw_canvas_interaction_targets(layout, source, index=-1):
    owner, prop, additional = canvas_interaction_target_storage(source, index)
    tree = source.id_data
    names = (getattr(owner, prop), *(entry.target for entry in additional))
    for slot, name in enumerate(names, start=-1):
        target = tree.nodes.get(name)
        label = (target.element_name or target.bl_label) if target else "Choose Target"
        row = layout.row(align=True)
        row.operator_context = 'INVOKE_DEFAULT'
        op = row.operator("node.armory_canvas_interaction_target", text=label, icon='VIEWZOOM')
        op.source, op.index, op.slot = source.name, index, slot
        if slot >= 0:
            remove = row.row(align=True)
            remove.operator_context = 'EXEC_DEFAULT'
            op = remove.operator("node.armory_canvas_interaction_target", text="", icon='X')
            op.source, op.index, op.slot, op.remove = source.name, index, slot, True
    row = layout.row()
    row.operator_context = 'INVOKE_DEFAULT'
    op = row.operator("node.armory_canvas_interaction_target", text="Add Target", icon='ADD')
    op.source, op.index, op.slot = source.name, index, -2


class NODE_OT_armory_canvas_interaction_target(Operator):
    bl_idname = "node.armory_canvas_interaction_target"
    bl_label = "Choose Interaction Target"
    bl_options = {'UNDO', 'INTERNAL'}
    bl_property = "choice"

    source: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    index: IntProperty(default=-1, options={'HIDDEN', 'SKIP_SAVE'})
    slot: IntProperty(default=-1, options={'HIDDEN', 'SKIP_SAVE'})
    remove: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})
    choice: EnumProperty(items=lambda self, context: _canvas_interaction_target_items,
                         options={'SKIP_SAVE'})

    def invoke(self, context, event):
        tree = canvas_shortcut_tree(context)
        source = tree.nodes.get(self.source) if tree is not None else None
        if not isinstance(source, ArmoryCanvasNodeBase) or not -1 <= self.index < len(source.click_behaviors):
            return {'CANCELLED'}
        owner, prop, additional = canvas_interaction_target_storage(source, self.index)
        used = {entry.target for slot, entry in enumerate(additional) if slot != self.slot}
        if self.slot != -1:
            used.add(getattr(owner, prop))
        _canvas_interaction_target_items[:] = [
            item for item in canvas_interaction_target_items(tree)
            if (item[0][5:] not in used if item[0].startswith("NODE:") else self.slot != -2)
        ]
        if not _canvas_interaction_target_items:
            self.report({'INFO'}, "All canvas elements are already assigned")
            return {'CANCELLED'}
        context.window_manager.invoke_search_popup(self)
        return {'FINISHED'}

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        source = tree.nodes.get(self.source) if tree else None
        if not isinstance(source, ArmoryCanvasNodeBase) or not -1 <= self.index < len(source.click_behaviors):
            return {'CANCELLED'}
        owner, prop, additional = canvas_interaction_target_storage(source, self.index)
        if not -2 <= self.slot < len(additional):
            return {'CANCELLED'}
        if self.remove or self.choice == _CLEAR_INTERACTION_TARGET:
            if self.slot >= 0:
                additional.remove(self.slot)
            elif self.slot == -1 and not self.remove:
                setattr(owner, prop, "")
            else:
                return {'CANCELLED'}
        elif self.choice.startswith("NODE:"):
            target = self.choice[5:]
            if not isinstance(tree.nodes.get(target), ArmoryCanvasNodeBase):
                return {'CANCELLED'}
            if (self.slot != -1 and target == getattr(owner, prop)
                    or any(entry.target == target for index, entry in enumerate(additional) if index != self.slot)):
                return {'CANCELLED'}
            if self.slot == -2:
                additional.add().target = target
            elif self.slot == -1:
                setattr(owner, prop, target)
            else:
                additional[self.slot].target = target
        else:
            return {'CANCELLED'}
        mark_tree_dirty(source, context)
        return {'FINISHED'}


class NODE_OT_armory_canvas_edit_click_behaviors(Operator):
    bl_idname = "node.armory_canvas_edit_click_behaviors"
    bl_label = "Edit Click Behaviors"
    bl_options = {'UNDO', 'INTERNAL'}

    source: StringProperty(options={'SKIP_SAVE'})
    index: IntProperty(default=-1, options={'SKIP_SAVE'})
    operation: EnumProperty(items=[('ADD', "Add", ""), ('REMOVE', "Remove", ""),
                                  ('UP', "Move Up", ""), ('DOWN', "Move Down", "")],
                            default='ADD', options={'SKIP_SAVE'})

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        source = tree.nodes.get(self.source) if tree is not None else None
        if not isinstance(source, ArmoryCanvasNodeBase):
            return {'CANCELLED'}
        behaviors = source.click_behaviors
        if self.operation == 'ADD':
            behaviors.add()
        elif not 0 <= self.index < len(behaviors):
            return {'CANCELLED'}
        elif self.operation == 'REMOVE':
            behaviors.remove(self.index)
        else:
            destination = self.index + (-1 if self.operation == 'UP' else 1)
            if not 0 <= destination < len(behaviors):
                return {'CANCELLED'}
            behaviors.move(self.index, destination)
        mark_tree_dirty(source, context)
        return {'FINISHED'}


_canvas_visibility_isolation = {}
_CANVAS_HIDE_ACTIONS = (
    ('ISOLATE', "Isolate", ""), ('HIDE', "Hide Selected", ""),
    ('UNHIDE', "Unhide Selected", ""), ('HIDE_INVERTED', "Hide Inverted Selection", ""),
    ('UNHIDE_INVERTED', "Unhide Inverted", ""), ('HIDE_ALL', "Hide All", ""),
    ('UNHIDE_ALL', "Unhide All", ""),
)


def canvas_change_visibility(tree, action):
    nodes = get_ordered_canvas_nodes(tree)
    selected = set(canvas_selected_nodes(tree))
    if action not in {key for key, _, _ in _CANVAS_HIDE_ACTIONS} and action != 'RESTORE':
        return False
    if action == 'ISOLATE':
        if not selected:
            return False
        _canvas_artboard_edits.pop(tree.session_uid, None)
        _canvas_visibility_isolation[tree.session_uid] = {node.as_pointer() for node in selected}
    elif action == 'RESTORE':
        artboard = _canvas_artboard_edits.pop(tree.session_uid, None)
        isolated = _canvas_visibility_isolation.pop(tree.session_uid, None)
        if artboard is None and isolated is None:
            return False
    else:
        targets = nodes if action.endswith('_ALL') else (
            node for node in nodes if (node in selected) != action.endswith('_INVERTED'))
        for node in targets:
            node.visible = action.startswith('UNHIDE')
    invalidate_canvas_geometry(tree)
    return True


class NODE_OT_armory_canvas_visibility(Operator):
    bl_idname = "node.armory_canvas_visibility"
    bl_label = "Canvas Visibility"
    bl_options = {'UNDO'}
    action: EnumProperty(items=[('MENU', "Hide Menu", ""), *_CANVAS_HIDE_ACTIONS,
                                ('RESTORE', "Exit Isolation", "")], options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and tree.as_pointer() not in _canvas_simulations

    def invoke(self, context, event):
        if self.action == 'MENU':
            context.window_manager.popup_menu(self.draw_menu, title="Hide Menu")
            return {'FINISHED'}
        return self.execute(context)

    @staticmethod
    def draw_menu(menu, context):
        menu.layout.operator_context = 'EXEC_DEFAULT'
        for action, label, _ in _CANVAS_HIDE_ACTIONS:
            menu.layout.operator("node.armory_canvas_visibility", text=label).action = action

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        if not canvas_change_visibility(tree, self.action):
            return {'PASS_THROUGH'} if self.action == 'RESTORE' else {'CANCELLED'}
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_selected_locks(Operator):
    bl_idname = "node.armory_canvas_selected_locks"
    bl_label = "Element Locks"
    bl_options = {'UNDO'}

    action: EnumProperty(items=[('MENU', "Element Locks", ""),
                                ('LOCK', "Lock Selected", ""),
                                ('UNLOCK', "Unlock Selected", "")], default='MENU', options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return canvas_shortcut_tree(context) is not None

    def invoke(self, context, event):
        if self.action != 'MENU':
            return self.execute(context)
        context.window_manager.popup_menu(self.draw_menu, title="Element Locks")
        return {'FINISHED'}

    @staticmethod
    def draw_menu(menu, context):
        menu.layout.operator_context = 'EXEC_DEFAULT'
        for action, label, icon in (('LOCK', "Lock Selected", 'LOCKED'),
                                    ('UNLOCK', "Unlock Selected", 'UNLOCKED')):
            menu.layout.operator("node.armory_canvas_selected_locks", text=label, icon=icon).action = action

    def execute(self, context):
        if self.action == 'MENU':
            return {'CANCELLED'}
        tree = canvas_shortcut_tree(context)
        locked = self.action == 'LOCK'
        targets = canvas_selected_nodes(tree)
        if not targets:
            return {'CANCELLED'}
        for node in targets:
            if not locked and node.children_locked:
                set_canvas_group_locked(node, False, include_parent=True)
            else:
                node.group_locked = locked
        mark_tree_dirty(tree, context)
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_bulk_locks(Operator):
    bl_idname = "node.armory_canvas_bulk_locks"
    bl_label = "Element Locks"
    bl_options = {'UNDO'}

    action: EnumProperty(items=[('LOCK', "Lock All", ""), ('UNLOCK', "Unlock All", ""),
                                ('INVERT', "Invert All Locks", "")])

    def execute(self, context):
        tree = context.space_data.node_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        for node in get_ordered_canvas_nodes(tree):
            node.group_locked = not node.group_locked if self.action == 'INVERT' else self.action == 'LOCK'
            node.children_locked = False
        sync_locked_group_selection(tree)
        context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_armory_canvas_delete_groups(Operator):
    bl_idname = "node.armory_canvas_delete_groups"
    bl_label = "Delete Elements"
    bl_description = "Delete matching elements. Shift-click a bulk action to delete only group parents"
    bl_options = {'UNDO'}

    include_locked: BoolProperty(default=False)
    groups_only: BoolProperty(default=True, options={'SKIP_SAVE', 'HIDDEN'})
    selected_only: BoolProperty(name="Delete Selected Elements", default=False, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        if self.selected_only:
            title = "Delete Selected Elements"
        else:
            self.groups_only = self.groups_only or event.shift
            scope = "Groups" if self.groups_only else "Elements"
            title = f"Delete All {scope}" if self.include_locked else f"Delete Unlocked {scope}"
        return context.window_manager.invoke_confirm(self, event, title=title)

    def execute(self, context):
        tree = context.space_data.node_tree
        if not isinstance(tree, ArmoryCanvasTree):
            return {'CANCELLED'}
        nodes = canvas_paint_order(tree)
        if self.selected_only:
            removed = {node for node in canvas_selected_nodes(tree) if not node.group_locked}
        else:
            removed = {node for node in nodes if (not self.groups_only or node_has_children(node)) and (
                self.include_locked or (not node.group_locked and not locked_group_for(node)))}
        if not removed:
            self.report({'INFO'}, "No elements to delete")
            return {'CANCELLED'}

        reparent = []
        for node in nodes:
            parent = get_parent_node(node)
            if node in removed or parent not in removed:
                continue
            while parent in removed:
                parent = get_parent_node(parent)
            reparent.append((node, parent, node.get_world_pos(tree)))

        # Parents that survive retain their positions before their children are adjusted.
        for node, parent, (x, y) in reparent:
            set_node_parent(tree, node, parent)
            ax, ay = node.get_anchor_origin(tree)
            node.pos_x, node.pos_y = int(x - ax), int(y - ay)
        for node in reversed(nodes):
            if node in removed:
                tree.nodes.remove(node)

        sync_locked_group_selection(tree)
        sync_active_element_index(tree, tree.nodes.active)
        mark_tree_dirty(tree, context)
        context.area.tag_redraw()
        self.report({'INFO'}, f"Deleted {len(removed)} element(s)")
        return {'FINISHED'}


class NODE_MT_armory_canvas_outliner_actions(Menu):
    bl_idname = "NODE_MT_armory_canvas_outliner_actions"
    bl_label = "Outliner Actions"

    def draw(self, context):
        layout = self.layout
        layout.operator("node.armory_canvas_toggle_selection", text="Select All",
                        icon='CHECKBOX_HLT').action = 'SELECT'
        layout.operator("node.armory_canvas_toggle_selection", text="Deselect All",
                        icon='CHECKBOX_DEHLT').action = 'DESELECT'
        layout.separator()
        for label, include_children in (("Duplicate", False), ("Duplicate + Hierarchy", True)):
            duplicate = layout.operator("node.armory_canvas_duplicate_hierarchy", text=label, icon='DUPLICATE')
            duplicate.include_children = include_children
            duplicate.allow_layers = True
        layout.separator()
        layout.menu("NODE_MT_armory_canvas_parent", icon='CONSTRAINT_BONE')
        layout.separator()
        layout.operator("node.armory_canvas_bulk_locks", text="Lock All", icon='LOCKED').action = 'LOCK'
        layout.operator("node.armory_canvas_bulk_locks", text="Unlock All", icon='UNLOCKED').action = 'UNLOCK'
        layout.operator("node.armory_canvas_bulk_locks", text="Invert All Locks").action = 'INVERT'
        layout.separator()
        layout.operator_context = 'INVOKE_DEFAULT'
        layout.operator("node.armory_canvas_delete_groups", text="Delete Element", icon='TRASH').selected_only = True
        unlocked = layout.operator("node.armory_canvas_delete_groups", text="Delete Unlocked", icon='TRASH')
        unlocked.include_locked = False
        unlocked.groups_only = False
        all_elements = layout.operator("node.armory_canvas_delete_groups", text="Delete All", icon='TRASH')
        all_elements.include_locked = True
        all_elements.groups_only = False


class NODE_PT_armory_canvas_outliner_hierarchy(ArmoryCanvasSidebarPanelBase):
    bl_label = "Hierarchy"
    bl_idname = "NODE_PT_armory_canvas_outliner_hierarchy"
    bl_order = 3

    @classmethod
    def poll(cls, context):
        return ArmoryCanvasSidebarPanelBase.poll(context) and bool(getattr(context.space_data, "node_tree", None))

    def draw(self, context):
        draw_canvas_hierarchy(self.layout, context.space_data.node_tree)


def canvas_hierarchy_matches(tree, hierarchy, node):
    mode = tree.hierarchy_filter
    if mode == 'LAYERS':
        return canvas_is_layer(node, hierarchy['parents'].get)
    if mode == 'LEVELS':
        depth = hierarchy['depths'].get(node, 0)
        return bool(hierarchy['children'].get(node)) and (not tree.hierarchy_level or depth < tree.hierarchy_level)
    kind = tree.hierarchy_element_type
    return kind == 'ALL' or int(kind) == canvas_shape_type(int(node.armory_type))


def canvas_hierarchy_change_level(tree, expand, all_levels=False):
    hierarchy = canvas_hierarchy_cache(tree)
    branches = [node for node, _, _ in hierarchy['hierarchy'] if hierarchy['children'].get(node)]
    if all_levels:
        targets = branches
    else:
        visible = [node for node in branches if not is_hidden_by_collapsed_ancestor(node)]
        candidates = [node for node in visible if node.outliner_expanded != expand]
        if not candidates:
            return
        depth = (min if expand else max)(hierarchy['depths'][node] for node in candidates)
        targets = [node for node in candidates if hierarchy['depths'][node] == depth]
    for node in targets:
        if node.outliner_expanded != expand:
            node.outliner_expanded = expand


def canvas_hierarchy_change_selection(tree, expand, scope):
    hierarchy = canvas_hierarchy_cache(tree)
    children = hierarchy['children']
    parent_of = hierarchy['parents'].get
    selected = canvas_selected_nodes(tree)
    if scope == 'SELECTED':
        for node in selected:
            if children.get(node) and node.outliner_expanded != expand:
                node.outliner_expanded = expand
        return

    roots = set()
    for node in selected:
        root = node if children.get(node) else parent_of(node)
        if scope == 'BRANCH':
            ancestor = node
            visited = set()
            while ancestor is not None and ancestor not in visited:
                if canvas_is_layer(ancestor, parent_of):
                    root = ancestor
                    break
                visited.add(ancestor)
                ancestor = parent_of(ancestor)
        if root is not None:
            roots.add(root)

    for root in roots:
        if any(other != root and is_ancestor_of(other, root, parent_of) for other in roots):
            continue
        candidates = []
        visited = set()
        stack = [(root, 0)]
        while stack:
            node, depth = stack.pop()
            if node in visited or not children.get(node):
                continue
            visited.add(node)
            if node.outliner_expanded != expand:
                candidates.append((node, depth))
            if scope == 'BRANCH' or node.outliner_expanded:
                stack.extend((child, depth + 1) for child in children[node])
        if candidates:
            target_depth = (min if expand else max)(depth for _, depth in candidates)
            for node, depth in candidates:
                if scope == 'BRANCH' or depth == target_depth:
                    node.outliner_expanded = expand


class NODE_OT_armory_canvas_hierarchy_levels(Operator):
    bl_idname = "node.armory_canvas_hierarchy_levels"
    bl_label = "Expand or Collapse Hierarchy"
    bl_options = {'INTERNAL', 'UNDO'}

    expand: BoolProperty(default=True)
    all_levels: BoolProperty(default=False)
    scope: EnumProperty(items=[
        ('GLOBAL', "Global Level", ""), ('SELECTED', "Selected Rows", ""),
        ('NEARBY', "Branch Level", ""), ('BRANCH', "Whole Layer or Branch", ""),
    ], default='GLOBAL', options={'HIDDEN', 'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and tree.is_editable and tree.as_pointer() not in _canvas_simulations

    @classmethod
    def description(cls, context, properties):
        action = "Expand" if properties.expand else "Collapse"
        return (f"{action} selected rows. Shift-click: one level in their branches. "
                "Ctrl-click: the entire containing layer or branch")

    def invoke(self, context, event):
        if self.scope == 'SELECTED':
            self.scope = 'BRANCH' if event.ctrl else 'NEARBY' if event.shift else 'SELECTED'
        return self.execute(context)

    def execute(self, context):
        tree = canvas_shortcut_tree(context)
        if self.scope == 'GLOBAL':
            canvas_hierarchy_change_level(tree, self.expand, self.all_levels)
        else:
            canvas_hierarchy_change_selection(tree, self.expand, self.scope)
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


def draw_canvas_hierarchy(layout, ntree):
    layout.row(align=True).prop(ntree, "hierarchy_filter", expand=True)
    if ntree.hierarchy_filter == 'LEVELS':
        layout.prop(ntree, "hierarchy_level")
    elif ntree.hierarchy_filter == 'ELEMENTS':
        layout.prop(ntree, "hierarchy_element_type")
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    row.enabled = bool(canvas_selected_nodes(ntree))
    for expand, label, icon in ((False, "Collapse", 'REMOVE'), (True, "Expand", 'ADD')):
        op = row.operator("node.armory_canvas_hierarchy_levels", text=label, icon=icon)
        op.expand, op.scope = expand, 'SELECTED'
    row = layout.row()
    row.template_list("NODE_UL_armory_canvas_elements", "", ntree, "nodes", ntree, "active_element_index", rows=6)
    col_btns = row.column(align=True)
    col_btns.operator("node.armory_canvas_move_element", text="", icon='TRIA_UP').direction = 'UP'
    col_btns.operator("node.armory_canvas_move_element", text="", icon='TRIA_DOWN').direction = 'DOWN'

    col_btns.menu("NODE_MT_armory_canvas_outliner_actions", text="", icon='DOWNARROW_HLT')
    col_btns.separator()
    selected = canvas_selected_nodes(ntree)
    active = ntree.nodes.active
    parent_button = col_btns.row()
    parent_button.enabled = active in selected and any(n != active and not canvas_is_layer(n) for n in selected)
    parent_button.operator("node.armory_canvas_parent_selected", text="", icon='FORWARD')
    unparent_button = col_btns.row()
    unparent_button.enabled = any(get_parent_node(n) is not None for n in selected)
    unparent_button.operator_context = 'INVOKE_DEFAULT'
    unparent = unparent_button.operator("node.armory_canvas_unparent", text="", icon='BACK')
    unparent.all_selected = True
    unparent.one_level = True

    actions = layout.row(align=True)
    actions.menu("NODE_MT_armory_canvas_copy_properties", text="Copy Properties", icon='COPYDOWN')
    paste = actions.row(align=True)
    paste.enabled = bool(_canvas_property_clipboard)
    paste.operator("node.armory_canvas_properties_clipboard", text="Paste Properties", icon='PASTEDOWN').action = 'PASTE'

    active = ntree.nodes.active
    if isinstance(active, ArmoryCanvasNodeBase) and not element_selection_locked(active):
        parent = get_parent_node(active)
        parent_name = parent.element_name if parent else "Canvas Root"
        layout.row(align=True).label(text=f"Parent: {parent_name}", icon='LINKED' if parent else 'NODE')


class NODE_OT_armory_canvas_hierarchy_popup(Operator):
    bl_idname = "node.armory_canvas_hierarchy_popup"
    bl_label = "Hierarchy"

    @classmethod
    def poll(cls, context):
        tree = canvas_shortcut_tree(context)
        return tree is not None and tree.as_pointer() not in _canvas_simulations

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=380)

    def draw(self, context):
        tree = canvas_shortcut_tree(context)
        if tree is not None:
            self.layout.label(text="Hierarchy")
            draw_canvas_hierarchy(self.layout, tree)

    def execute(self, context):
        return {'FINISHED'}


class NODE_PT_armory_canvas_selection(ArmoryCanvasSidebarPanelBase):
    bl_label = "Prefab"
    bl_idname = "NODE_PT_armory_canvas_selection"
    bl_parent_id = "NODE_PT_armory_canvas_outliner_hierarchy"

    def draw(self, context):
        tree = self.get_tree_or_warn(context, self.layout)
        if not tree:
            return
        row = self.layout.row(align=True)
        row.operator("node.armory_canvas_save_prefab", icon='EXPORT')
        row.operator("node.armory_canvas_place_prefab", icon='IMPORT')
        self.layout.operator("node.armory_canvas_place_prefab", text="Place Linked Component", icon='LINKED').linked = True


class NODE_PT_armory_canvas_element_properties(ArmoryCanvasSidebarPanelBase):
    bl_label = "Element Properties"
    bl_idname = "NODE_PT_armory_canvas_element_properties"
    bl_parent_id = "NODE_PT_armory_canvas_outliner_hierarchy"

    @classmethod
    def poll(cls, context):
        if not super().poll(context):
            return False
        tree = context.space_data.edit_tree
        return tree is not None and isinstance(tree.nodes.active, ArmoryCanvasNodeBase)

    def draw(self, context):
        node = context.space_data.edit_tree.nodes.active
        node.draw_element_properties(context, self.layout)


class NODE_PT_armory_canvas_viewport_and_grid(ArmoryCanvasSidebarPanelBase):
    bl_label = "View"
    bl_idname = "NODE_PT_armory_canvas_viewport_and_grid"
    bl_order = 4
    bl_options = {'DEFAULT_CLOSED'}
    def draw(self, context):
        self.get_tree_or_warn(context, self.layout)

class NODE_PT_armory_canvas_viewport_gizmos_nodes(ArmoryCanvasSidebarPanelBase):
    bl_label = "Settings"
    bl_idname = "NODE_PT_armory_canvas_viewport_gizmos_nodes"
    bl_parent_id = "NODE_PT_armory_canvas_viewport_and_grid"

    @classmethod
    def poll(cls, context):
        return ArmoryCanvasSidebarPanelBase.poll(context) and bool(getattr(context.space_data, "node_tree", None))

    def draw(self, context):
        ntree = context.space_data.node_tree
        layout = self.layout
        draw_canvas_view_settings(layout, ntree)

class NODE_PT_armory_canvas_grid_and_snapping(ArmoryCanvasSidebarPanelBase):
    bl_label = "Grid & Snapping"
    bl_idname = "NODE_PT_armory_canvas_grid_and_snapping"
    bl_parent_id = "NODE_PT_armory_canvas_viewport_and_grid"

    @classmethod
    def poll(cls, context):
        return ArmoryCanvasSidebarPanelBase.poll(context) and bool(getattr(context.space_data, "node_tree", None))

    def draw(self, context):
        ntree = context.space_data.node_tree
        layout = self.layout
        draw_canvas_grid_settings(layout, ntree)


def draw_canvas_grid_settings(layout, ntree):
    row = layout.row(align=True)
    row.prop(ntree, "show_grid", text="Show", toggle=True, icon='GRID')
    row.prop(ntree, "extend_grid", text="Full View", toggle=True, icon='FULLSCREEN_ENTER')
    layout.prop(ntree, "grid_color", text="Grid Color")
    layout.prop(ntree, "grid_subdivide")
    if ntree.grid_subdivide:
        row = layout.row(align=True)
        row.prop(ntree, "grid_subdivisions")
        row.prop(ntree, "grid_sub_color")
    draw_canvas_snapping(layout, ntree)

_ARMORY_RUNTIME_MEMBERS = r'''
	// Extended editor metadata. Older canvases continue through the original renderer.
	static var canvasPlusLayout: Map<Int, CanvasPlusBox>;
	static var canvasPlusOverflow: Map<Int, Array<Float>>;
	static var canvasPlusState: CanvasPlusState;
	static var canvasPlusClip: CanvasPlusRect;
	static var canvasPlusWheelUsed = false;
	static var canvasPlusRenderScale = 1.0;

	static inline function canvasPlusFeatures(element: TElement): Dynamic
		return Reflect.field(element, "_editor_features");

	static inline function canvasPlusField(features: Dynamic, key: String): Dynamic
		return features == null ? null : Reflect.field(features, key);

	static function canvasPlusNumber(features: Dynamic, key: String, fallback: Float): Float {
		var value = canvasPlusField(features, key);
		return value == null ? fallback : value;
	}

	static function canvasPlusBound(element: TElement, axis: Int, size: Int): Int {
		var data = canvasPlusFeatures(element);
		var minimum: Array<Int> = canvasPlusField(data, "min_size");
		var maximum: Array<Int> = canvasPlusField(data, "max_size");
		var low = minimum == null ? 1 : Std.int(Math.max(1, minimum[axis]));
		var high = maximum == null || maximum[axis] == 0 ? 2147483647
			: Std.int(Math.max(low, maximum[axis]));
		return Std.int(Math.max(low, Math.min(high, size)));
	}

	static function canvasPlusRound(value: Float): Int {
		var floor = Math.floor(value);
		return value - floor == .5 ? floor + (floor & 1) : Math.round(value);
	}

	static function canvasPlusStretch(element: TElement, axis: Int, inGroup: Bool): Bool {
		var data = Reflect.field(element, inGroup ? "_editor_layout_stretch" : "_editor_stretch");
		var mode = canvasPlusField(data, "mode");
		return mode == "BOTH" || mode == (axis == 0 ? "WIDTH" : "HEIGHT");
	}

	static function canvasPlusSize(element: TElement, parentSize: Int, axis: Int): Int {
		var preferred: Array<Int> = Reflect.field(element, "_editor_layout_preferred_size");
		var size = preferred != null && preferred.length == 2 ? preferred[axis]
			: (axis == 0 ? element.width : element.height);
		if (canvasPlusStretch(element, axis, false)) {
			var offsets: Array<Int> = canvasPlusField(Reflect.field(element, "_editor_stretch"), "offsets");
			if (offsets != null && offsets.length == 2) size = parentSize + offsets[axis];
		}
		return canvasPlusBound(element, axis, size);
	}

	static function canvasPlusBegin(ui: Zui, canvas: TCanvas, stock: Bool) {
		canvasPlusRenderScale = ui.SCALE();
		canvasPlusClip = null;
		canvasPlusWheelUsed = false;
		canvasPlusState = cast Reflect.field(canvas, "_canvasPlusState");
		canvasPlusLayout = null;
		canvasPlusOverflow = null;
		var reflow = false;
		for (element in canvas.elements) {
			var group = Reflect.field(element, "_editor_layout_group");
			var mode = canvasPlusField(group, "mode");
			var features = canvasPlusFeatures(element);
			if (features != null && canvasPlusState == null) {
				canvasPlusState = {scroll: new Map(), steps: new Map(), switches: new Map(),
					dragId: null, dragAxis: -1, dragGrab: 0};
				Reflect.setField(canvas, "_canvasPlusState", canvasPlusState);
			}
			if (mode == "GRID" || mode == "VERTICAL" || mode == "HORIZONTAL"
				|| canvasPlusField(features, "min_size") != null || canvasPlusField(features, "max_size") != null
				|| canvasPlusField(features, "scroll_axes") != null
                || canvasPlusField(features, "limit_child_margin") == true) reflow = true;
		}
		if (canvasPlusState != null && !ui.inputDown && !ui.inputReleased) canvasPlusState.dragId = null;
		if (!reflow) return;
		canvasPlusLayout = new Map();
		canvasPlusOverflow = new Map();
		var byId = new Map<Int, TElement>();
		for (element in canvas.elements) byId.set(element.id, element);
		var width = Std.int(canvas.width / Math.max(.001, canvasPlusRenderScale));
		var height = Std.int(canvas.height / Math.max(.001, canvasPlusRenderScale));
		for (element in canvas.elements) {
			if (element.parent == null)
				canvasPlusArrange(element, canvasPlusManual(element, width, height), byId, 0);
		}
	}

	static function canvasPlusManual(element: TElement, parentW: Int, parentH: Int): CanvasPlusBox {
		var manual: Array<Int> = Reflect.field(element, "_editor_layout_manual");
		var width = canvasPlusSize(element, parentW, 0);
		var height = canvasPlusSize(element, parentH, 1);
		var anchor: Int = element.anchor == null ? 0 : element.anchor;
		var x = element.x, y = element.y;
		if (manual != null && manual.length == 3) {
			x = manual[0];
			y = manual[1];
			anchor = manual[2];
		}
		return {x: x, y: y, width: width, height: height, managed: false,
			ax: canvasPlusRound((parentW - width) * (anchor % 3) / 2),
			ay: canvasPlusRound((parentH - height) * Std.int(anchor / 3) / 2)};
	}

	static function canvasPlusArrange(element: TElement, box: CanvasPlusBox,
			byId: Map<Int, TElement>, depth: Int): Array<Float> {
		canvasPlusLayout.set(element.id, box);
		var content: Array<Int> = canvasPlusField(canvasPlusFeatures(element), "scroll_content");
		var axesEnabled: Array<Bool> = canvasPlusField(canvasPlusFeatures(element), "scroll_axes");
		var layoutBox = box;
		if (content != null && content.length == 2 && axesEnabled != null && axesEnabled.length == 2) {
			layoutBox = cast Reflect.copy(box);
			if (axesEnabled[0]) layoutBox.width = Std.int(Math.max(box.width, content[0]));
			if (axesEnabled[1]) layoutBox.height = Std.int(Math.max(box.height, content[1]));
		}
		var far: Array<Float> = [layoutBox.width, layoutBox.height];
		if (element.children == null || depth >= 128) return far;
		var children = new Array<TElement>();
		var group = Reflect.field(element, "_editor_layout_group");
		var mode = canvasPlusField(group, "mode");
		if (mode == "GRID" || mode == "HORIZONTAL" || mode == "VERTICAL") {
			for (index in 0...element.children.length) {
				var child = byId.get(element.children[element.children.length - index - 1]);
				if (child != null && child.visible != false
					&& canvasPlusField(Reflect.field(child, "_editor_layout_group"), "ignore") != true) children.push(child);
			}
			if (canvasPlusField(group, "reverse") == true) children.reverse();
		}
		var margin: Array<Int> = canvasPlusField(canvasPlusFeatures(element), "child_margin");
		var limitMargin = canvasPlusField(canvasPlusFeatures(element), "limit_child_margin") == true
			&& margin != null && margin.length == 4;
		var leading = [0, 0], trailing = [0, 0];
		if (limitMargin) {
			var spans = [layoutBox.width, layoutBox.height];
			for (axis in 0...2) {
				leading[axis] = Std.int(Math.min(margin[2 * axis], Math.max(0, spans[axis] - 1)));
				trailing[axis] = Std.int(Math.min(margin[2 * axis + 1], Math.max(0, spans[axis] - leading[axis] - 1)));
			}
			if (group != null) {
				var padding: Array<Int> = canvasPlusField(group, "padding");
				if (padding == null || padding.length != 4) padding = [0, 0, 0, 0];
				group = Reflect.copy(group);
				Reflect.setField(group, "padding", [padding[0] + leading[0], padding[1] + trailing[0],
					padding[2] + leading[1], padding[3] + trailing[1]]);
			}
		}
		var boxes = canvasPlusGroup(group, mode, layoutBox, children);
		for (id in element.children) {
			var child = byId.get(id);
			if (child == null || child.visible == false || canvasPlusLayout.exists(id)) continue;
			var childBox = boxes.get(id);
			if (childBox == null) childBox = canvasPlusManual(child, box.width, box.height);
			if (limitMargin) {
				var right = layoutBox.width - trailing[0], bottom = layoutBox.height - trailing[1];
				childBox.width = Std.int(Math.min(childBox.width, Math.max(1, right - leading[0])));
				childBox.height = Std.int(Math.min(childBox.height, Math.max(1, bottom - leading[1])));
				childBox.x = Std.int(Math.max(leading[0], Math.min(right - childBox.width, childBox.x + childBox.ax)));
				childBox.y = Std.int(Math.max(leading[1], Math.min(bottom - childBox.height, childBox.y + childBox.ay)));
				childBox.ax = childBox.ay = 0;
				childBox.managed = true;
			}
			var childFar = canvasPlusArrange(child, childBox, byId, depth + 1);
			if (canvasPlusField(canvasPlusFeatures(child), "scroll_axes") != null)
				childFar = [childBox.width, childBox.height];
			far[0] = Math.max(far[0], childBox.x + childBox.ax + childFar[0]);
			far[1] = Math.max(far[1], childBox.y + childBox.ay + childFar[1]);
		}
		var axes: Array<Bool> = canvasPlusField(canvasPlusFeatures(element), "scroll_axes");
		if (axes != null && axes.length == 2) {
			canvasPlusOverflow.set(element.id, [
				axes[0] ? Math.max(0, far[0] - box.width) : 0,
				axes[1] ? Math.max(0, far[1] - box.height) : 0,
			]);
		}
		return far;
	}

	static function canvasPlusEqualParts(available: Int, spacing: Int, count: Int): Array<Int> {
		var gap = count > 1 ? Std.int(Math.min(spacing, Math.max(0, Math.floor((available - count) / (count - 1))))) : 0;
		var usable = Std.int(Math.max(count, available - gap * (count - 1)));
		return [Std.int(usable / count), usable % count, gap];
	}

	static function canvasPlusGroup(group: Dynamic, mode: String, parent: CanvasPlusBox,
			children: Array<TElement>): Map<Int, CanvasPlusBox> {
		var boxes = new Map<Int, CanvasPlusBox>();
		var count = children.length;
		if (count == 0) return boxes;
		var padding: Array<Int> = canvasPlusField(group, "padding");
		if (padding == null || padding.length != 4) padding = [0, 0, 0, 0];
		var origin = [padding[0], padding[2]];
		var available = [Std.int(Math.max(0, parent.width - padding[0] - padding[1])),
			Std.int(Math.max(0, parent.height - padding[2] - padding[3]))];
		var spacing = Std.int(canvasPlusNumber(group, "spacing", 0));
		var alignment = Std.parseInt(Std.string(canvasPlusField(group, "alignment")));
		if (alignment == null || alignment < 0 || alignment > 8) alignment = 0;
		var align = [alignment % 3 / 2, Std.int(alignment / 3) / 2];
		var horizontal = mode == "HORIZONTAL";
		var main = horizontal ? 0 : 1;
		var cross = 1 - main;

		var control: Array<Bool> = canvasPlusField(group, "control_size");
		var force: Array<Bool> = canvasPlusField(group, "force_expand");
		if (control == null || control.length != 2) control = [false, false];
		if (force == null || force.length != 2) force = [false, false];
		if (mode == "GRID") {
			var columns = Std.int(Math.max(1, canvasPlusNumber(group, "grid_columns", 2)));
			var rows = Std.int(Math.max(canvasPlusNumber(group, "grid_rows", 2), Math.ceil(count / columns)));
			var parts = [canvasPlusEqualParts(available[0], spacing, columns),
				canvasPlusEqualParts(available[1], spacing, rows)];
			for (i in 0...count) {
				var indices = [i % columns, Std.int(i / columns)];
				var pos = origin.copy();
				var size = available.copy();
				for (axis in 0...2) {
					var part = parts[axis];
					var index = indices[axis];
					var slot = part[0] + (index < part[1] ? 1 : 0);
					size[axis] = canvasPlusBound(children[i], axis, slot);
					pos[axis] += index * (part[0] + part[2]) + Std.int(Math.min(index, part[1]))
						+ canvasPlusRound((slot - size[axis]) * align[axis]);
				}
				boxes.set(children[i].id, canvasPlusCell(pos, size));
			}
			return boxes;
		}
		if (canvasPlusField(group, "proportional") == true) {
			var sizes = [for (child in children) canvasPlusPreferredSize(child)];
			var minimumSlot = 1;
			for (i in 0...count) {
				var minimum = control[main] ? canvasPlusBound(children[i], main, 1) : sizes[i][main];
				minimumSlot = Std.int(Math.max(minimumSlot, minimum));
			}
			var usable = Std.int(Math.max(available[main] - spacing * (count - 1), minimumSlot * count));
			var share = Std.int(usable / count), remainder = usable % count;
			var cursor = 0;
			for (i in 0...count) {
				var slots = available.copy();
				slots[main] = share + (i < remainder ? 1 : 0);
				var pos = origin.copy();
				pos[main] += cursor;
				var size = sizes[i];
				for (axis in 0...2) {
					if (control[axis]) size[axis] = canvasPlusBound(children[i], axis, slots[axis]);
					pos[axis] += canvasPlusRound((slots[axis] - size[axis]) * align[axis]);
				}
				boxes.set(children[i].id, canvasPlusCell(pos, size));
				cursor += slots[main] + spacing;
			}
			return boxes;
		}

		var preferred = new Array<Array<Int>>();
		var mins = new Array<Int>();
		var slots = new Array<Int>();
		var flex = new Array<Int>();
		var free = available[main] - spacing * (count - 1);
		for (i in 0...count) {
			var child = children[i];
			preferred.push(canvasPlusPreferredSize(child));
			mins.push(canvasPlusBound(child, main, 1));
			var stretch = control[main] && canvasPlusStretch(child, main, true);
			var slot = stretch ? mins[i] : preferred[i][main];
			slots.push(slot);
			free -= slot;
			if (force[main] || stretch) flex.push(i);
		}
		if (free < 0 && control[main]) {
			var capacity = 0;
			for (i in 0...count) capacity += slots[i] - mins[i];
			var shrink = Std.int(Math.min(capacity, -free));
			var seen = 0, used = 0;
			for (i in 0...count) {
				seen += slots[i] - mins[i];
				var target = capacity == 0 ? 0 : canvasPlusRound(shrink * seen / capacity);
				slots[i] -= target - used;
				used = target;
			}
			free += shrink;
		}
		while (flex.length > 0 && free > 0) {
			var share = Std.int(free / flex.length), remainder = free % flex.length;
			var remaining = new Array<Int>(), distributed = 0;
			for (i in 0...flex.length) {
				var index = flex[i];
				var offer = share + (i < remainder ? 1 : 0);
				var extra = canvasPlusBound(children[index], main, slots[index] + offer) - slots[index];
				slots[index] += extra;
				distributed += extra;
				if (extra == offer) remaining.push(index);
			}
			if (distributed == 0) break;
			free -= distributed;
			flex = remaining;
		}
		var cursor = canvasPlusRound(free * align[main]);
		var crossSlot = Std.int(Math.max(1, available[cross]));
		for (i in 0...count) {
			var child = children[i];
			var size = preferred[i];
			if (control[main]) size[main] = slots[i];
			if (control[cross] && (canvasPlusStretch(child, cross, true) || force[cross])) size[cross] = crossSlot;
			else if (control[cross]) size[cross] = Std.int(Math.min(size[cross], crossSlot));
			size[cross] = canvasPlusBound(child, cross, size[cross]);
			var pos = origin.copy();
			pos[main] += cursor + canvasPlusRound((slots[i] - size[main]) * align[main]);
			pos[cross] += canvasPlusRound((available[cross] - size[cross]) * align[cross]);
			boxes.set(child.id, canvasPlusCell(pos, size));
			cursor += slots[i] + spacing;
		}
		return boxes;
	}

	static function canvasPlusPreferredSize(child: TElement): Array<Int> {
		var size: Array<Int> = Reflect.field(child, "_editor_layout_preferred_size");
		if (size == null || size.length != 2) size = [child.width, child.height];
		return [canvasPlusBound(child, 0, size[0]), canvasPlusBound(child, 1, size[1])];
	}

	static inline function canvasPlusCell(pos: Array<Int>, size: Array<Int>): CanvasPlusBox
		return {x: pos[0], y: pos[1], width: size[0], height: size[1], ax: 0, ay: 0, managed: true};

	static function canvasPlusRect(x: Float, y: Float, w: Float, height: Float): CanvasPlusRect
		return {x: x, y: y, w: w, h: height};

	static function canvasPlusIntersect(a: CanvasPlusRect, b: CanvasPlusRect): CanvasPlusRect {
		if (a == null) return b;
		var x = Math.max(a.x, b.x), y = Math.max(a.y, b.y);
		return canvasPlusRect(x, y, Math.max(0, Math.min(a.x + a.w, b.x + b.w) - x),
			Math.max(0, Math.min(a.y + a.h, b.y + b.h) - y));
	}

	static inline function canvasPlusContains(rect: CanvasPlusRect, x: Float, y: Float): Bool
		return rect == null || (x >= rect.x && y >= rect.y && x < rect.x + rect.w && y < rect.y + rect.h);

	static function canvasPlusScissor(g: kha.graphics2.Graphics, rect: CanvasPlusRect) {
		if (rect == null) g.disableScissor();
		else {
			var x = Std.int(Math.max(0, Math.floor(rect.x)));
			var y = Std.int(Math.max(0, Math.floor(rect.y)));
			var right = Math.min(screenW, Math.ceil(rect.x + rect.w));
			var bottom = Math.min(screenH, Math.ceil(rect.y + rect.h));
			g.scissor(x, y, Std.int(Math.max(0, right - x)), Std.int(Math.max(0, bottom - y)));
		}
	}

	static function canvasPlusScroll(ui: Zui, element: TElement, rect: CanvasPlusRect, overlay: Bool): CanvasPlusScroll {
		var limits = canvasPlusOverflow == null ? null : canvasPlusOverflow.get(element.id);
		if (limits == null) return null;
		var scroll = canvasPlusState.scroll.get(element.id);
		if (scroll == null) {
			scroll = {offset: [0.0, 0.0], limits: [0.0, 0.0]};
			canvasPlusState.scroll.set(element.id, scroll);
		}
		var previousColor = ui.g.color;
		var width = rect.w, height = rect.h;
		var thickness = Math.min(8 * canvasPlusRenderScale, Math.min(width / 3, height / 3));
		var activeClip = canvasPlusIntersect(canvasPlusClip, rect);
		var hovered = canvasPlusContains(activeClip, ui.inputX, ui.inputY);
		for (axis in 0...2) {
			var total = axis == 0 ? width : height;
			var limit = limits[axis] * canvasPlusRenderScale;
			scroll.limits[axis] = limit;
			scroll.offset[axis] = Math.max(0, Math.min(limit, scroll.offset[axis]));
			if (limit <= 0) continue;
			var start = axis == 0 ? rect.x : rect.y;
			var track = Math.max(1, total - (limits[1 - axis] > 0 ? thickness : 0));
			var thumb = Math.min(track, Math.max(thickness, track * total / (total + limit)));
			var travel = track - thumb;
			var delta = travel * scroll.offset[axis] / limit;
			var bar = axis == 0 ? canvasPlusRect(rect.x, rect.y + height - thickness, track, thickness)
				: canvasPlusRect(rect.x + width - thickness, rect.y, thickness, track);
			var pointer = axis == 0 ? ui.inputX : ui.inputY;
			if (!overlay && travel > 0 && ui.inputEnabled && ui.inputStarted && hovered
				&& canvasPlusState.dragId == null && canvasPlusContains(bar, ui.inputX, ui.inputY)) {
				var local = pointer - start;
				canvasPlusState.dragGrab = local >= delta && local <= delta + thumb ? local - delta : thumb / 2;
				canvasPlusState.dragId = element.id;
				canvasPlusState.dragAxis = axis;
			}
			if (!overlay && travel > 0 && canvasPlusState.dragId == element.id && canvasPlusState.dragAxis == axis) {
				scroll.offset[axis] = Math.max(0, Math.min(limit, (pointer - start - canvasPlusState.dragGrab) / travel * limit));
			}
			if (overlay) {
				ui.g.color = 0xb50a0f14;
				ui.g.fillRect(bar.x, bar.y, bar.w, bar.h);
				ui.g.color = 0xff809cab;
				ui.g.fillRect(bar.x + (axis == 0 ? delta : 0), bar.y + (axis == 1 ? delta : 0),
					axis == 0 ? thumb : bar.w, axis == 1 ? thumb : bar.h);
			}
		}
		if (overlay && hovered && ui.inputEnabled && ui.inputWheelDelta != 0 && !canvasPlusWheelUsed) {
			var axis = (ui.isShiftDown || scroll.limits[1] <= 0) && scroll.limits[0] > 0 ? 0 : 1;
			var value = Math.max(0, Math.min(scroll.limits[axis],
				scroll.offset[axis] + ui.inputWheelDelta * 36 * canvasPlusRenderScale));
			if (value != scroll.offset[axis]) {
				scroll.offset[axis] = value;
				canvasPlusWheelUsed = true;
			}
		}
		ui.g.color = previousColor;
		return scroll;
	}

	static function canvasPlusGrey(color: Int): Int {
		var value = Std.int((((color >>> 16) & 255) * .2126 + ((color >>> 8) & 255) * .7152
			+ (color & 255) * .0722) * .6 + 30);
		return (color & 0xff000000) | (value << 16) | (value << 8) | value;
	}

	static function canvasPlusRadius(rect: CanvasPlusRect, radius: Float): Float
		return Math.max(0, Math.min(radius, Math.min(rect.w, rect.h) / 2));

	static function canvasPlusRoundRect(g: kha.graphics2.Graphics, rect: CanvasPlusRect,
			radius: Float, filled: Bool, strength: Float = 1) {
		var r = canvasPlusRadius(rect, radius);
		var x = rect.x, y = rect.y, right = x + rect.w, bottom = y + rect.h;
		if (r <= 0) {
			if (filled) g.fillRect(x, y, rect.w, rect.h);
			else g.drawRect(x, y, rect.w, rect.h, strength);
			return;
		}
		var centers = [[right - r, y + r], [right - r, bottom - r], [x + r, bottom - r], [x + r, y + r]];
		var points = new Array<Array<Float>>();
		for (corner in 0...4) {
			for (step in 0...9) {
				var angle = (corner - 1 + step / 8) * Math.PI / 2;
				points.push([centers[corner][0] + Math.cos(angle) * r, centers[corner][1] + Math.sin(angle) * r]);
			}
		}
		for (i in 0...points.length) {
			var a = points[i], b = points[(i + 1) % points.length];
			if (filled) g.fillTriangle(x + rect.w / 2, y + rect.h / 2, a[0], a[1], b[0], b[1]);
			else g.drawLine(a[0], a[1], b[0], b[1], strength);
		}
	}

	static function canvasPlusShape(g: kha.graphics2.Graphics, element: TElement, rect: CanvasPlusRect, radius: Float) {
		var stroke = element.strength == null ? 1 : element.strength;
		switch (element.type) {
			case Button, FRectangle, Rectangle:
				canvasPlusRoundRect(g, rect, radius, element.type != Rectangle, stroke);
			case FTriangle, Triangle, FCircle, Circle:
				var x = rect.x, y = rect.y, w = rect.w, height = rect.h;
				var points = element.type == FTriangle || element.type == Triangle
					? [[x + w / 2, y], [x + w, y + height], [x, y + height]]
					: [for (i in 0...48) [x + w / 2 + w / 2 * Math.cos(i * Math.PI / 24),
						y + height / 2 + height / 2 * Math.sin(i * Math.PI / 24)]];
				for (i in 0...points.length) {
					var a = points[i], b = points[(i + 1) % points.length];
					if (element.type == FTriangle || element.type == FCircle)
						g.fillTriangle(x + w / 2, y + height / 2, a[0], a[1], b[0], b[1]);
					else g.drawLine(a[0], a[1], b[0], b[1], stroke);
				}
			default:
		}
	}

	static function canvasPlusSlices(source: Float, destination: Float, leading: Int, trailing: Int): Array<Array<Float>> {
		var clip = Math.min(1, source / Math.max(1, leading + trailing));
		var left = leading * clip, right = trailing * clip;
		var scale = Math.min(canvasPlusRenderScale, destination / Math.max(1, left + right));
		return [[0, left, source - right, source], [0, left * scale, destination - right * scale, destination]];
	}

	static function canvasPlusImage(ui: Zui, canvas: TCanvas, element: TElement,
			rect: CanvasPlusRect, borders: Array<Int>): Bool {
		var image: kha.Image = getAsset(canvas, element.asset);
		if (image == null || isFontAsset(element.asset) || image.width <= 0 || image.height <= 0) return false;
		var x = canvasPlusSlices(image.width, rect.w, borders[0], borders[1]);
		var y = canvasPlusSlices(image.height, rect.h, borders[2], borders[3]);
		ui.g.color = element.color == null ? 0xffffffff : element.color;
		for (row in 0...3) for (column in 0...3) {
			var sw = x[0][column + 1] - x[0][column], sh = y[0][row + 1] - y[0][row];
			var dw = x[1][column + 1] - x[1][column], dh = y[1][row + 1] - y[1][row];
			if (sw > 0 && sh > 0 && dw > 0 && dh > 0)
				ui.g.drawScaledSubImage(image, x[0][column], y[0][row], sw, sh,
					rect.x + x[1][column], rect.y + y[1][row], dw, dh);
		}
		if (ui.getReleased(rect.h)) canvasPlusEvent(element);
		return true;
	}

	static function canvasPlusLines(text: String, width: Float, measure: String->Float): Array<String> {
		var result = new Array<String>();
		var whitespace = ~/\s+/g;
		for (paragraph in StringTools.replace(StringTools.replace(text, "\r\n", "\n"), "\r", "\n").split("\n")) {
			var line = "";
			for (word in whitespace.split(StringTools.trim(paragraph))) {
				if (word == "") continue;
				var candidate = line == "" ? word : line + " " + word;
				if (line != "" && measure(candidate) > width) {
					result.push(line);
					line = "";
					candidate = word;
				}
				if (measure(candidate) <= width) line = candidate;
				else {
					var chunk = "";
					var strings = new haxe.iterators.StringIteratorUnicode(word);
					for (code in strings) {
						var character = String.fromCharCode(code);
						if (chunk != "" && measure(chunk + character) > width) {
							result.push(chunk);
							chunk = "";
						}
						chunk += character;
					}
					line = chunk;
				}
			}
			result.push(line);
		}
		return result;
	}

	static function canvasPlusFontSize(ui: Zui, element: TElement): Int {
		var mode = Reflect.field(element, "font_mode");
		var fixed = Reflect.field(element, "font_size");
		var size = mode == "FIXED" ? (fixed == null ? 24 : fixed) : mode == "HEIGHT"
			? Math.max(4, Math.min(256, Math.round(element.height * .72))) : ui.t.FONT_SIZE;
		return Std.int(Math.max(1, Math.round(size * canvasPlusRenderScale)));
	}

	static function canvasPlusLabel(ui: Zui, element: TElement, rect: CanvasPlusRect,
			text: String, color: Int, align: Int, wrap: Bool, width: Float = 0) {
		if (text == null || text == "" || ui.ops.font == null) return;
		var font = ui.ops.font;
		var size = canvasPlusFontSize(ui, element);
		ui.g.font = font;
		ui.g.fontSize = size;
		ui.g.color = color;
		var explicitPadding = Reflect.field(element, "text_offset");
		var pad = (explicitPadding == null ? ui.t.TEXT_OFFSET : explicitPadding) * canvasPlusRenderScale;
		var limit = Math.max(1, (width > 0 ? Math.min(width, rect.w) : rect.w) - pad * 2);
		var measure = function(value: String): Float return font.width(size, value);
		var lines = wrap ? canvasPlusLines(text, limit, measure) : [text];
		var lineHeight = font.height(size);
		var row = Math.max(lineHeight, size);
		var free = rect.h - lineHeight - (lines.length - 1) * row;
		var vertical = Reflect.field(element, "text_vertical_align");
		var offset = vertical == "TOP" ? 0 : vertical == "BOTTOM" ? Math.max(0, free) : Math.max(0, free / 2);
		for (i in 0...lines.length) {
			var line = lines[i];
			var w = measure(line);
			var x = align == 1 ? (rect.w - w) / 2 : align == 2 ? rect.w - w - pad : pad;
			var y = offset + i * row;
			if (y < rect.h) ui.g.drawString(line, rect.x + x, rect.y + y);
		}
	}

	static inline function canvasPlusEvent(element: TElement) {
		if (element.event != null && element.event != "") events.push(element.event);
	}

	static function canvasPlusEndColor(ui: Zui, rect: CanvasPlusRect, idle: Int, hover: Int, pressed: Int): Int {
		if (!ui.enabled || !ui.inputEnabled || !canvasPlusContains(rect, ui.inputX, ui.inputY)) return idle;
		return ui.inputDown && canvasPlusContains(rect, ui.inputStartedX, ui.inputStartedY) ? pressed : hover;
	}

	static function canvasPlusClick(ui: Zui, rect: CanvasPlusRect): Bool {
		return ui.enabled && ui.inputEnabled && ui.inputReleased
			&& canvasPlusContains(rect, ui.inputX, ui.inputY)
			&& canvasPlusContains(rect, ui.inputStartedX, ui.inputStartedY);
	}

	static function canvasPlusDrawSpecial(ui: Zui, canvas: TCanvas, element: TElement,
			rect: CanvasPlusRect, data: Dynamic, disabled: Bool): Bool {
		if (data == null && element.type != Radio) return false;
		var theme = getTheme(canvas.theme);
		if (theme == null) theme = ui.t;
		var radius = canvasPlusNumber(data, "radius", 0) * canvasPlusRenderScale;
		if (canvasPlusField(data, "shadow") == true) {
			var offset: Array<Int> = canvasPlusField(data, "shadow_offset");
			if (offset != null && offset.length == 2) {
				ui.g.color = Std.int(canvasPlusNumber(data, "shadow_color", 0x59000000));
				canvasPlusShape(ui.g, element, canvasPlusRect(rect.x + offset[0] * canvasPlusRenderScale,
					rect.y + offset[1] * canvasPlusRenderScale, rect.w, rect.h), radius);
			}
		}
		var base = getColor(element.color, theme.BUTTON_COL);
		var text = getColor(element.color_text, element.type == Button ? theme.BUTTON_TEXT_COL : theme.TEXT_COL);
		var hover = getColor(element.color_hover, theme.BUTTON_HOVER_COL);
		var pressed = getColor(element.color_press, theme.BUTTON_PRESSED_COL);
		if (disabled) {
			base = canvasPlusGrey(base); text = canvasPlusGrey(text);
			hover = base; pressed = base;
		}
		var align: Int = element.alignment == null ? 0 : element.alignment;
		var variant = canvasPlusField(data, "variant");
		switch (element.type) {
			case Text:
				if (canvasPlusField(data, "wrap") == true) {
					var clip = canvasPlusIntersect(canvasPlusClip, canvasPlusIntersect(rect, canvasPlusRect(0, 0, screenW, screenH)));
					if (clip.w > 0 && clip.h > 0) {
						if (element.rotation == null || element.rotation == 0) canvasPlusScissor(ui.g, clip);
						canvasPlusLabel(ui, element, rect, getText(canvas, element), text, align, true,
							canvasPlusNumber(data, "wrap_width", 0) * canvasPlusRenderScale);
						if (element.rotation == null || element.rotation == 0) canvasPlusScissor(ui.g, canvasPlusClip);
					}
					return true;
				}
			case Image:
				var borders: Array<Int> = canvasPlusField(data, "slice");
				if (borders != null && borders.length == 4) return canvasPlusImage(ui, canvas, element, rect, borders);
			case TextInput:
				if (disabled) {
					var handle = h.nest(element.id);
					if (ui.textSelectedHandle == handle) ui.deselectText();
					if (ui.submitTextHandle == handle) ui.submitTextHandle = null;
					handle.changed = false;
					ui.g.color = canvasPlusGrey(getColor(element.color, theme.ACCENT_COL));
					ui.g.fillRect(rect.x, rect.y, rect.w, rect.h);
					var label = handle.text == "" ? getText(canvas, element) : handle.text;
					canvasPlusLabel(ui, element, rect, label, text, align, false);
					return true;
				}
			case Button:
				if (variant == "STEPPER") {
					var min = canvasPlusNumber(data, "step_min", 0), max = Math.max(min, canvasPlusNumber(data, "step_max", 100));
					var step = Math.max(.000001, canvasPlusNumber(data, "step", 1));
					var handle = h.nest(element.id);
					if (!canvasPlusState.steps.exists(element.id))
						canvasPlusState.steps.set(element.id, Math.max(min, Math.min(max, canvasPlusNumber(data, "step_value", min))));
					handle.value = canvasPlusState.steps.get(element.id);
					var edge = Math.min(rect.h, rect.w / 3);
					var minus = canvasPlusRect(rect.x, rect.y, edge, rect.h);
					var plus = canvasPlusRect(rect.x + rect.w - edge, rect.y, edge, rect.h);
					var direction = canvasPlusClick(ui, minus) ? -1 : canvasPlusClick(ui, plus) ? 1 : 0;
					var value = Math.max(min, Math.min(max, handle.value + direction * step));
					handle.changed = handle.value != value;
					if (handle.changed) {
						handle.value = value;
						canvasPlusState.steps.set(element.id, value);
						canvasPlusEvent(element);
					}
					ui.g.color = base;
					canvasPlusRoundRect(ui.g, rect, radius, true);
					var idle = Std.int(canvasPlusNumber(data, "end_color", theme.ACCENT_HOVER_COL));
					if (disabled) idle = canvasPlusGrey(idle);
					ui.g.color = canvasPlusEndColor(ui, minus, idle, hover, pressed);
					canvasPlusRoundRect(ui.g, minus, radius, true);
					ui.g.color = canvasPlusEndColor(ui, plus, idle, hover, pressed);
					canvasPlusRoundRect(ui.g, plus, radius, true);
					canvasPlusLabel(ui, element, minus, "-", text, 1, false);
					canvasPlusLabel(ui, element, plus, "+", text, 1, false);
					var precision = Math.min(6, Math.max(0, Math.ceil(-Math.log(step) / Math.log(10)) + 2));
					var divisor = Math.pow(10, precision);
					canvasPlusLabel(ui, element, canvasPlusRect(rect.x + edge, rect.y, rect.w - 2 * edge, rect.h),
						Std.string(Math.fround(handle.value * divisor) / divisor), text, align, false);
					return true;
				}
				if (radius > 0 || disabled) {
					ui.g.color = ui.getPushed(rect.h) ? pressed : ui.getHover(rect.h) ? hover : base;
					canvasPlusRoundRect(ui.g, rect, radius, true);
					canvasPlusLabel(ui, element, rect, getText(canvas, element), text, align, false);
					if (ui.getReleased(rect.h)) canvasPlusEvent(element);
					return true;
				}
			case Radio:
				var radioStyle = canvasPlusField(data, "radio_style");
				// Keep the stock inline radio behavior for legacy multi-option elements.
				if (radioStyle == null && (element.text == null || element.text.indexOf(";") == -1))
					radioStyle = "RECT";
				if (radioStyle == "RECT" || radioStyle == "DOT") {
					var selection: Map<Int, Int> = Reflect.field(canvas, "radioGroupSelection");
					if (selection == null) {
						selection = new Map<Int, Int>();
						Reflect.setField(canvas, "radioGroupSelection", selection);
					}
					var groupId = element.parent == null ? -1 : element.parent;
					var selected = selection.get(groupId) == element.id;
					if (!disabled && !selected && canvasPlusClick(ui, rect)) {
						selection.set(groupId, element.id);
						selected = true;
						canvasPlusEvent(element);
					}
					var accent = disabled ? canvasPlusGrey(theme.ACCENT_SELECT_COL) : theme.ACCENT_SELECT_COL;
					var normal = getColor(element.color, theme.ACCENT_COL);
					if (disabled) normal = canvasPlusGrey(normal);
					var labelRect = rect;
					ui.g.color = normal;
					if (radioStyle == "DOT") {
						var side = Math.min(rect.h * .66, Math.min(rect.w, 30 * canvasPlusRenderScale));
						if (side > 0) {
							var y = rect.y + (rect.h - side) / 2;
							canvasPlusRoundRect(ui.g, canvasPlusRect(rect.x, y, side, side), side / 2, false);
							if (selected) {
								ui.g.color = element.color == null ? accent : normal;
								canvasPlusRoundRect(ui.g, canvasPlusRect(rect.x + side / 4, y + side / 4,
									side / 2, side / 2), side / 4, true);
							}
							labelRect = canvasPlusRect(rect.x + side, rect.y, rect.w - side, rect.h);
						}
					}
					else {
						ui.g.color = selected && element.color == null ? accent : normal;
						ui.g.fillRect(rect.x, rect.y, rect.w, rect.h);
						if (selected && element.color != null) {
							ui.g.color = accent;
							ui.g.drawRect(rect.x, rect.y, rect.w, rect.h, 2 * canvasPlusRenderScale);
						}
					}
					canvasPlusLabel(ui, element, labelRect, getText(canvas, element), text, align, false);
					return true;
				}
			case Check:
				if (variant == "SWITCH") {
					var handle = h.nest(element.id);
					if (!canvasPlusState.switches.exists(element.id))
						canvasPlusState.switches.set(element.id, canvasPlusField(data, "switch_value") == true);
					handle.selected = canvasPlusState.switches.get(element.id);
					handle.changed = canvasPlusClick(ui, rect);
					if (handle.changed) {
						handle.selected = !handle.selected;
						canvasPlusState.switches.set(element.id, handle.selected);
						canvasPlusEvent(element);
					}
					var track = Math.min(rect.h * .66, rect.w / 2);
					var y = rect.y + (rect.h - track) / 2;
					var color: Int = handle.selected ? theme.HIGHLIGHT_COL : theme.ACCENT_COL;
					ui.g.color = disabled ? canvasPlusGrey(color) : color;
					canvasPlusRoundRect(ui.g, canvasPlusRect(rect.x, y, track * 2, track), track / 2, true);
					var inset = track * .12, thumb = track - inset * 2;
					ui.g.color = text;
					canvasPlusRoundRect(ui.g, canvasPlusRect(rect.x + inset + (handle.selected ? track : 0), y + inset,
						thumb, thumb), thumb / 2, true);
					canvasPlusLabel(ui, element, canvasPlusRect(rect.x + track * 2, rect.y, rect.w - track * 2, rect.h),
						getText(canvas, element), text, align, false);
					return true;
				}
			case ProgressBar, CProgressBar:
				if (canvasPlusField(data, "progress_label") == true) {
					var ratio = Math.max(0, Math.min(1, element.progress_at / Math.max(1, element.progress_total)));
					var label = element.text == null || element.text == "" ? Math.round(ratio * 100) + "%" : element.text;
					var fill = getColor(element.color_progress, theme.ACCENT_COL);
					ui.g.color = base;
					if (element.type == ProgressBar) {
						ui.g.fillRect(rect.x, rect.y, rect.w, rect.h);
						if (ratio > 0) {
							ui.g.color = fill;
							ui.g.fillRect(rect.x, rect.y, rect.w * ratio, rect.h);
							if (ui.ops.font != null) {
								var width = ui.ops.font.width(ui.fontSize, label);
								var overridePadding = Reflect.field(element, "text_offset");
								var pad = (overridePadding == null ? ui.t.TEXT_OFFSET : overridePadding) * canvasPlusRenderScale;
								var left = align == 1 ? (rect.w - width) / 2 : align == 2 ? rect.w - width - pad : pad;
								if (rect.w * ratio > left)
									text = Std.int(canvasPlusNumber(data, "progress_covered_text_color", text));
							}
						}
					}
					else {
						var rx = rect.w / 2, ry = rect.h / 2;
						var stroke = Math.min(Math.max(1, element.strength == null ? 1 : element.strength)
							* canvasPlusRenderScale, Math.min(rx, ry) * .8);
						for (pass in 0...2) {
							var fraction = pass == 0 ? 1. : ratio;
							if (fraction == 0) continue;
							ui.g.color = pass == 0 ? base : fill;
							var count = Math.ceil(72 * fraction);
							for (i in 0...count) {
								var a = i * fraction * Math.PI * 2 / count - Math.PI / 2;
								var b = (i + 1) * fraction * Math.PI * 2 / count - Math.PI / 2;
								var ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
								var x = rect.x + rx, y = rect.y + ry;
								var ax = x + rx * ca, ay = y + ry * sa;
								var bx = x + rx * cb, by = y + ry * sb;
								var ix = x + (rx - stroke) * ca, iy = y + (ry - stroke) * sa;
								var jx = x + (rx - stroke) * cb, jy = y + (ry - stroke) * sb;
								ui.g.fillTriangle(ax, ay, bx, by, jx, jy);
								ui.g.fillTriangle(ax, ay, jx, jy, ix, iy);
							}
						}
					}
					canvasPlusLabel(ui, element, rect, label, text, align, false);
					return true;
				}
			case Rectangle, FRectangle:
				if (radius > 0) {
					ui.g.color = base;
					canvasPlusShape(ui.g, element, rect, radius);
					return true;
				}
			default:
		}
		return false;
	}
'''

_ARMORY_RUNTIME_TYPES = r'''
private typedef CanvasPlusBox = {
	var x: Float;
	var y: Float;
	var width: Int;
	var height: Int;
	var ax: Int;
	var ay: Int;
	var managed: Bool;
}

private typedef CanvasPlusRect = {
	var x: Float;
	var y: Float;
	var w: Float;
	var h: Float;
}

private typedef CanvasPlusScroll = {
	var offset: Array<Float>;
	var limits: Array<Float>;
}

private typedef CanvasPlusState = {
	var scroll: Map<Int, CanvasPlusScroll>;
	var steps: Map<Int, Float>;
	var switches: Map<Int, Bool>;
	var dragId: Null<Int>;
	var dragAxis: Int;
	var dragGrab: Float;
}
'''

_ARMORY_RUNTIME_MARKER = '// Armory Canvas Editor extended features v7'


def update_runtime_rotation_scope(source):
    return source.replace(
        "if (canvasPlusScrollScope) {\n\t\t\tif (rotated) ui.g.popTransformation();",
        "if (canvasPlusScrollScope) {",
    ).replace(
        "if (rotated) ui.g.pushRotation(element.rotation, ui._x + scaled(element.width) / 2, ui._y + scaled(element.height) / 2);",
        """if (rotated) {
            var pivot: Array<Float> = canvasPlusField(canvasPlusFeatures(element), "pivot");
            ui.g.pushRotation(element.rotation, ui._x + scaled(element.width) * (pivot == null ? .5 : pivot[0]),
                ui._y + scaled(element.height) * (pivot == null ? .5 : 1 - pivot[1]));
        }""",
    ).replace(
        "} else if (rotated) ui.g.popTransformation();",
        "}\n\t\tif (rotated) ui.g.popTransformation();",
    )


_ARMORY_INTERACTION_LEGACY_MARKER = "// Armory Canvas Editor interactions v1"
_ARMORY_INTERACTION_MARKER = "// Armory Canvas Editor interactions v2"
_ARMORY_INTERACTION_MEMBERS = r''' 
    static var canvasInteractionState: Dynamic;
    static var canvasInteractionNodes: Map<Int, TElement>;
    static var canvasInteractionOrder: Map<Int, Int>;
    static var canvasInteractionBlockers: Array<Dynamic>;
    static var canvasInteractionNextBlockers: Array<Dynamic>;
    static var canvasInteractionPending: Dynamic;

    static function canvasInteractionBegin(canvas: TCanvas) {
        canvasInteractionNodes = null;
        canvasInteractionPending = null;
        for (element in canvas.elements) {
            var data = canvasPlusFeatures(element);
            if (canvasPlusField(data, "click") != null || canvasPlusField(data, "block_pointer_behind") == true
                || canvasPlusField(data, "mouse_filter") == "IGNORE") {
                canvasInteractionNodes = new Map();
                break;
            }
        }
        if (canvasInteractionNodes == null) return;
        canvasInteractionOrder = new Map();
        for (index in 0...canvas.elements.length) {
            var element = canvas.elements[index];
            canvasInteractionNodes.set(element.id, element);
            canvasInteractionOrder.set(element.id, index);
        }
        canvasInteractionState = Reflect.field(canvas, "_canvasInteractionState");
        if (canvasInteractionState == null) {
            canvasInteractionState = {visible: new Map<Int, Bool>(), dialogs: new Map<Int, Dynamic>(), blockers: []};
            Reflect.setField(canvas, "_canvasInteractionState", canvasInteractionState);
        }
        canvasInteractionBlockers = cast canvasInteractionState.blockers;
        canvasInteractionNextBlockers = [];
    }

    static function canvasInteractionVisible(element: TElement): Bool {
        if (canvasInteractionNodes == null) return element.visible != false;
        var visible: Map<Int, Bool> = cast canvasInteractionState.visible;
        return visible.exists(element.id) ? visible.get(element.id) == true : element.visible != false;
    }

    static function canvasInteractionBlocks(id: Int, x: Float, y: Float): Bool {
        for (blocker in canvasInteractionBlockers) {
            if (blocker.order <= canvasInteractionOrder.get(id) || !canvasPlusContains(blocker.rect, x, y)) continue;
            var node = canvasInteractionNodes.get(blocker.id);
            while (node != null && canvasInteractionVisible(node)) {
                if (node.parent == null) return true;
                node = canvasInteractionNodes.get(node.parent);
            }
        }
        return false;
    }

    static function canvasInteractionElement(ui: Zui, element: TElement, rect: CanvasPlusRect, suppressed: Bool) {
        var features = canvasPlusFeatures(element);
        var order = canvasInteractionOrder.get(element.id);
        if (canvasPlusField(features, "block_pointer_behind") == true) {
            var bounds = canvasPlusClip == null ? rect : canvasPlusIntersect(rect, canvasPlusClip);
            if (bounds.w > 0 && bounds.h > 0)
                canvasInteractionNextBlockers.push({id: element.id, order: order, rect: bounds});
        }
        var click = canvasPlusField(features, "click");
        if (click != null && !suppressed && canvasPlusField(features, "disabled") != true
            && canvasPlusClick(ui, rect)
            && (canvasInteractionPending == null || order > canvasInteractionPending.order))
            canvasInteractionPending = {order: order, rule: click, extras: canvasPlusField(features, "click_behaviors")};
    }

    static function canvasInteractionEnd() {
        if (canvasInteractionNodes == null) return;
        canvasInteractionState.blockers = canvasInteractionNextBlockers;
        if (canvasInteractionPending == null) return;
        canvasInteractionApplyRule(canvasInteractionPending.rule);
        var extras: Array<Dynamic> = cast canvasInteractionPending.extras;
        if (extras != null) for (rule in extras) canvasInteractionApplyRule(rule);
    }

    static function canvasInteractionApplyRule(rule: Dynamic) {
        canvasInteractionApplyTarget(rule, rule.target);
        var additional: Array<Int> = cast canvasPlusField(rule, "additional_targets");
        if (additional != null) for (id in additional) canvasInteractionApplyTarget(rule, id);
    }

    static function canvasInteractionApplyTarget(rule: Dynamic, id: Int) {
        var target = canvasInteractionNodes.get(id);
        if (target == null) return;
        var visible: Map<Int, Bool> = cast canvasInteractionState.visible;
        var dialogs: Map<Int, Dynamic> = cast canvasInteractionState.dialogs;
        switch (rule.action) {
            case "SHOW": visible.set(target.id, true);
            case "HIDE": visible.set(target.id, false);
            case "TOGGLE": visible.set(target.id, !canvasInteractionVisible(target));
            case "OPEN_DIALOG":
                dialogs.set(target.id, rule);
                visible.set(target.id, true);
            case "CONFIRM":
                var payload = dialogs.get(target.id);
                if (payload != null && payload.event != null && payload.event != "") events.push(payload.event);
                visible.set(target.id, false);
            default:
        }
    }

    static function canvasInteractionText(element: TElement): TElement {
        var role = canvasPlusField(canvasPlusFeatures(element), "dialog_role");
        if (role != "TITLE" && role != "MESSAGE") return element;
        var dialogs: Map<Int, Dynamic> = cast canvasInteractionState.dialogs;
        var parent = element.parent;
        while (parent != null) {
            var payload = dialogs.get(parent);
            if (payload != null) {
                var text: String = role == "TITLE" ? payload.title : payload.message;
                if (text == null || text == "") return element;
                var result = Reflect.copy(element);
                result.text = text;
                return result;
            }
            var node = canvasInteractionNodes.get(parent);
            parent = node == null ? null : node.parent;
        }
        return element;
    }
'''


def install_canvas_interactions(source):
    source = source.replace("align, false, 0, false, ui.fontSize);", "align, false);")
    if _ARMORY_INTERACTION_MARKER in source:
        return source
    if _ARMORY_INTERACTION_LEGACY_MARKER in source:
        start = "    static function canvasInteractionElement("
        end = "    static function canvasInteractionText("
        if source.count(start) != 1 or source.count(end) != 1 or source.index(start) >= source.index(end):
            raise ValueError("Unsupported installed Canvas.hx interaction block")
        updated = _ARMORY_INTERACTION_MEMBERS[_ARMORY_INTERACTION_MEMBERS.index(start):_ARMORY_INTERACTION_MEMBERS.index(end)]
        source = source[:source.index(start)] + updated + source[source.index(end):]
        return source.replace(_ARMORY_INTERACTION_LEGACY_MARKER, _ARMORY_INTERACTION_MARKER, 1)
    edits = (
        ('class Canvas {', 'class Canvas {\n\t' + _ARMORY_INTERACTION_MARKER + '\n' + _ARMORY_INTERACTION_MEMBERS),
        ('\t\tui.g = g;', '\t\tui.g = g;\n\t\tcanvasInteractionBegin(canvas);'),
        ('\n\t\treturn events;', '\n\t\tcanvasInteractionEnd();\n\t\treturn events;'),
        ('if (element == null || element.visible == false) return;', '''if (element == null || !canvasInteractionVisible(element)) return;
        if (canvasInteractionNodes != null) element = canvasInteractionText(element);'''),
        ('if (canvasPlusDisabled) {\n\t\t\tui.enabled = false;', '''if (canvasInteractionNodes != null) {
            canvasPlusSuppressInput = canvasPlusSuppressInput
                || canvasInteractionBlocks(element.id, ui.inputX, ui.inputY)
                || ((ui.inputDown || ui.inputReleased)
                    && canvasInteractionBlocks(element.id, ui.inputStartedX, ui.inputStartedY));
            canvasInteractionElement(ui, element, canvasPlusRectNow, canvasPlusSuppressInput);
        }
        if (canvasPlusDisabled) {
			ui.enabled = false;'''),
    )
    for anchor, replacement in edits:
        if source.count(anchor) != 1:
            raise ValueError(f"Unsupported Canvas.hx interaction hook {anchor!r} ({source.count(anchor)} matches)")
        source = source.replace(anchor, replacement, 1)
    return source


_ARMORY_MENU_NAVIGATION = r'''
    static var canvasMenu: Dynamic;
    static var canvasMenuNext: Array<Dynamic>;
    static var canvasMenuModal: Null<Int>;
    static var canvasMenuClick: Null<Int>;
    static var canvasMenuPad: kha.input.Gamepad;
    static var canvasMenuPadCommand: String;
    static var canvasMenuPadDown = new Map<Int, Bool>();

    static function canvasMenuPadButton(button: Int, value: Float) {
        if (value <= 0.5) {
            canvasMenuPadDown.remove(button);
            return;
        }
        if (canvasMenuPadDown.exists(button)) return;
        canvasMenuPadDown.set(button, true);
        var command = switch (button) {
            case 0: "activate";
            case 1: "back";
            case 12: "up";
            case 13: "down";
            case 14: "left";
            case 15: "right";
            default: null;
        };
        if (command != null) canvasMenuPadCommand = command;
    }

    static function canvasMenuChoose(entries: Array<Dynamic>, current: Null<Int>, command: String): Null<Int> {
        if (entries.length == 0) return null;
        var index = -1;
        for (i in 0...entries.length) if (entries[i].id == current) index = i;
        if (index < 0) {
            for (entry in entries) if (entry.initial) return entry.id;
            return entries[0].id;
        }
        if (command == "next") return entries[(index + 1) % entries.length].id;
        if (command == "previous") return entries[(index + entries.length - 1) % entries.length].id;
        var dx = command == "left" ? -1 : command == "right" ? 1 : 0;
        var dy = command == "up" ? -1 : command == "down" ? 1 : 0;
        if (dx == 0 && dy == 0) return current;
        var best = Math.POSITIVE_INFINITY;
        var selected = current;
        for (entry in entries) {
            var x = entry.x - entries[index].x, y = entry.y - entries[index].y;
            var forward = x * dx + y * dy;
            var score = forward + 2 * Math.abs(x * dy - y * dx);
            if (forward > 0 && score < best) {
                best = score;
                selected = entry.id;
            }
        }
        return selected;
    }

    static function canvasMenuBegin(ui: Zui, canvas: TCanvas) {
        canvasMenu = null;
        canvasMenuClick = null;
        canvasMenuModal = null;
        if (canvasPlusField(Reflect.field(canvas, "_editor_contract"), "menu_navigation") != true) return;
        canvasMenuNext = [];
        canvasMenu = Reflect.field(canvas, "_canvasMenuNavigation");
        if (canvasMenu == null) {
            canvasMenu = {entries: [], focus: null, modal: null, history: new Map<Int, Int>()};
            Reflect.setField(canvas, "_canvasMenuNavigation", canvasMenu);
        }
        var pad = kha.input.Gamepad.get();
        if (pad != canvasMenuPad) {
            if (canvasMenuPad != null) canvasMenuPad.remove(null, canvasMenuPadButton);
            canvasMenuPad = pad;
            canvasMenuPadDown.clear();
            canvasMenuPadCommand = null;
            if (pad != null) pad.notify(null, canvasMenuPadButton);
        }
        var command = canvasMenuPadCommand;
        canvasMenuPadCommand = null;
        if (!ui.enabled || !ui.inputEnabled || ui.textSelectedHandle != null || ui.inputDown || ui.inputReleased) return;
        if (ui.isKeyPressed) {
            command = switch (ui.key) {
                case kha.input.KeyCode.Tab: ui.isShiftDown ? "previous" : "next";
                case kha.input.KeyCode.Left: "left";
                case kha.input.KeyCode.Right: "right";
                case kha.input.KeyCode.Up: "up";
                case kha.input.KeyCode.Down: "down";
                case kha.input.KeyCode.Return, kha.input.KeyCode.Space: "activate";
                case kha.input.KeyCode.Escape: "back";
                default: command;
            };
        }
        if (command == null) return;
        if (command == "back" && canvasMenu.modal != null) {
            var visible: Map<Int, Bool> = cast canvasInteractionState.visible;
            visible.set(canvasMenu.modal, false);
            canvasMenuEmit(canvasMenu.modal, "navigation_cancel_event");

        }
        else {
            canvasMenuFocus(canvasMenuChoose(cast canvasMenu.entries, canvasMenu.focus, command));
            if (command == "activate") canvasMenuClick = canvasMenu.focus;
        }
    }

    static function canvasMenuEmit(id: Null<Int>, key: String) {
        if (id == null) return;
        var element = canvasInteractionNodes.get(id);
        if (element == null) return;
        var name: String = canvasPlusField(canvasPlusFeatures(element), key);
        if (name != null && name != "") events.push(name);
    }

    static function canvasMenuFocus(id: Null<Int>) {
        if (id == canvasMenu.focus) return;
        canvasMenuEmit(canvasMenu.focus, "navigation_blur_event");
        canvasMenu.focus = id;
        canvasMenuEmit(id, "navigation_focus_event");
    }

    static function canvasMenuCollect(ui: Zui, element: TElement, rect: CanvasPlusRect, data: Dynamic) {
        if (canvasMenu == null) return;
        var bounds = canvasPlusIntersect(rect, canvasPlusRect(0, 0, screenW, screenH));
        if (canvasPlusClip != null) bounds = canvasPlusIntersect(bounds, canvasPlusClip);
        if (bounds.w <= 0 || bounds.h <= 0) return;
        if (canvasPlusField(data, "navigation_modal") == true) canvasMenuModal = element.id;
        if ((element.type != Button && element.type != Check && element.type != Radio)
            || canvasPlusField(data, "variant") == "STEPPER" || canvasPlusField(data, "disabled") == true
            || canvasPlusField(data, "navigation_skip") == true) return;
        var x = bounds.x + bounds.w / 2, y = bounds.y + bounds.h / 2;
        canvasMenuNext.push({id: element.id, x: x, y: y,
            initial: canvasPlusField(data, "navigation_default") == true});
        if (ui.inputEnabled && ui.enabled && ui.inputReleased && canvasPlusContains(bounds, ui.inputX, ui.inputY)
            && canvasPlusContains(bounds, ui.inputStartedX, ui.inputStartedY)
            && canvasPlusField(data, "mouse_filter") != "IGNORE")
            canvasMenu.picked = element.id;
    }

    static function canvasMenuWithin(id: Int, modal: Int): Bool {
        var element = canvasInteractionNodes.get(id);
        while (element != null) {
            if (element.id == modal) return true;
            element = element.parent == null ? null : canvasInteractionNodes.get(element.parent);
        }
        return false;
    }

    static function canvasMenuEnd() {
        if (canvasMenu == null) return;
        var oldModal: Null<Int> = canvasMenu.modal;
        var focus: Null<Int> = canvasMenu.focus;
        if (canvasMenu.picked != null && (oldModal == null || canvasMenuWithin(canvasMenu.picked, oldModal)))
            focus = canvasMenu.picked;
        canvasMenu.picked = null;
        if (oldModal != canvasMenuModal) {
            var history: Map<Int, Int> = cast canvasMenu.history;
            var previous = oldModal == null ? -1 : oldModal;
            if (focus == null) history.remove(previous);
            else history.set(previous, focus);
            focus = history.get(canvasMenuModal == null ? -1 : canvasMenuModal);
            canvasMenu.modal = canvasMenuModal;
        }
        var entries = canvasMenuModal == null ? canvasMenuNext
            : [for (item in canvasMenuNext) if (canvasMenuWithin(item.id, canvasMenuModal)) item];
        entries.sort(function(a, b) {
            if (a.y != b.y) return a.y < b.y ? -1 : 1;
            if (a.x != b.x) return a.x < b.x ? -1 : 1;
            return a.id - b.id;
        });
        canvasMenu.entries = entries;
        canvasMenuFocus(canvasMenuChoose(entries, focus, null));
    }

    static function canvasMenuPointer(ui: Zui, element: TElement, rect: CanvasPlusRect): Array<Float> {
        if (canvasMenuClick == null || canvasMenuClick != element.id || ui.inputReleased) return null;
        var bounds = canvasPlusClip == null ? rect : canvasPlusIntersect(rect, canvasPlusClip);
        if (bounds.w <= 0 || bounds.h <= 0) return null;
        var previous = [ui.inputX, ui.inputY, ui.inputStartedX, ui.inputStartedY];
        ui.inputReleased = true;
        ui.inputX = ui.inputStartedX = bounds.x + bounds.w / 2;
        ui.inputY = ui.inputStartedY = bounds.y + bounds.h / 2;
        return previous;
    }

    static function canvasMenuRestore(ui: Zui, pointer: Array<Float>) {
        if (pointer == null) return;
        ui.inputReleased = false;
        ui.inputX = pointer[0];
        ui.inputY = pointer[1];
        ui.inputStartedX = pointer[2];
        ui.inputStartedY = pointer[3];
    }

    /** Push a value when gameplay changes. All widgets sharing the key are updated. */
    public static function setCanvasData(canvas: TCanvas, key: String, value: Dynamic): Int {
        if (key == null || key == "") return 0;
        var changed = 0;
        for (element in canvas.elements) {
            if (canvasPlusField(canvasPlusFeatures(element), "game_data_key") != key) continue;
            if (element.type == Text && Std.isOfType(value, String)) {
                element.text = value;
                changed++;
            }
            else if ((element.type == ProgressBar || element.type == CProgressBar) && Std.isOfType(value, Int)) {
                element.progress_at = Std.int(Math.max(0, Math.min(element.progress_total, value)));
                changed++;
            }
        }
        return changed;
    }

    /** Update exported HUD values from gameplay code using stable canvas element IDs. */
    public static function setCanvasElementText(canvas: TCanvas, id: Int, text: String): Bool {
        for (element in canvas.elements) if (element.id == id) {
            element.text = text;
            return true;
        }
        return false;
    }

    public static function setCanvasElementProgress(canvas: TCanvas, id: Int, value: Int): Bool {
        for (element in canvas.elements) if (element.id == id && (element.type == ProgressBar || element.type == CProgressBar)) {
            element.progress_at = Std.int(Math.max(0, Math.min(element.progress_total, value)));
            return true;
        }
        return false;
    }
'''


def build_armory_canvas_runtime(source):
    source = build_armory_canvas_menu_runtime(source)
    marker = '// Armory Canvas Editor centered images v1'
    if marker in source:
        return source
    anchor = 'var x = canvasPlusSlices(image.width, rect.w, borders[0], borders[1]);'
    handler = 'if (borders != null && borders.length == 4) return canvasPlusImage(ui, canvas, element, rect, borders);'
    if source.count(anchor) != 1 or source.count(handler) != 1:
        raise ValueError("Unsupported Canvas.hx centered image renderer")
    source = source.replace(anchor, marker + r'''
        if (borders == null) {
            var scale = Math.min(rect.w / image.width, rect.h / image.height);
            var w = image.width * scale, h = image.height * scale;
            ui.g.color = element.color == null ? 0xffffffff : element.color;
            ui.g.drawScaledImage(image, rect.x + (rect.w - w) / 2, rect.y + (rect.h - h) / 2, w, h);
            if (ui.getReleased(rect.h)) canvasPlusEvent(element);
            return true;
        }
        ''' + anchor, 1)
    return source.replace(handler, handler + r'''
                if (canvasPlusField(data, "keep_aspect_ratio") == true)
                    return canvasPlusImage(ui, canvas, element, rect, null);''', 1)


def build_armory_canvas_menu_runtime(source):
    source = build_armory_canvas_mouse_runtime(source)
    marker = "// Armory Canvas Editor menu navigation v1"
    if marker in source:
        return source

    def insert(anchor, replacement):
        nonlocal source
        if source.count(anchor) != 1:
            raise ValueError(f"Unsupported Canvas.hx menu navigation hook {anchor!r}")
        source = source.replace(anchor, replacement, 1)

    insert('class Canvas {', 'class Canvas {\n    ' + marker + '\n' + _ARMORY_MENU_NAVIGATION)
    insert('if (canvasInteractionNodes == null) return;\n        canvasInteractionOrder = new Map();',
           'if (canvasInteractionNodes == null && canvasPlusField(Reflect.field(canvas, "_editor_contract"), "menu_navigation") == true)\n'
           '            canvasInteractionNodes = new Map();\n'
           '        if (canvasInteractionNodes == null) return;\n        canvasInteractionOrder = new Map();')
    insert('canvasInteractionBegin(canvas);', 'canvasInteractionBegin(canvas);\n'
           '        canvasMenuBegin(ui, canvas);')
    start = source.index('        var click = canvasPlusField(features, "click");',
                         source.index('    static function canvasInteractionElement('))
    end = source.index('\n    }', start)
    source = source[:start] + r'''        var hitBounds = canvasPlusClip == null ? rect : canvasPlusIntersect(rect, canvasPlusClip);
        if (suppressed || !canvasPlusClick(ui, hitBounds)) return;
        var receiver = element;
        var data = features;
        var click = canvasPlusField(data, "click");
        var nativeControl = element.type == Button || element.type == Check || element.type == Radio
            || element.type == Combo || element.type == Slider || element.type == TextInput
            || element.type == KeyInput || element.type == TextArea;
        if (click == null && !nativeControl && (element.event == null || element.event == "")
            && canvasPlusField(data, "mouse_filter") == "PASS") {
            while (receiver.parent != null) {
                receiver = canvasInteractionNodes.get(receiver.parent);
                if (receiver == null) return;
                data = canvasPlusFeatures(receiver);
                click = canvasPlusField(data, "click");
                if (canvasPlusField(data, "mouse_filter") != "IGNORE" && click != null) break;
                click = null;
                if (canvasPlusField(data, "mouse_filter") == "STOP") return;
            }
        }
        if (click == null || canvasPlusField(data, "disabled") == true) return;
        if (canvasInteractionPending == null || order >= canvasInteractionPending.order)
            canvasInteractionPending = {order: order, rule: click, extras: canvasPlusField(data, "click_behaviors")};''' + source[end:]
    insert('canvasInteractionEnd();\n\t\treturn events;', 'canvasInteractionEnd();\n        canvasMenuEnd();\n\t\treturn events;')
    target = 'if (canvasInteractionNodes != null) {\n            canvasPlusSuppressInput'
    insert(target, 'var canvasMenuSaved = canvasMenuPointer(ui, element, canvasPlusRectNow);\n'
           '        if (!canvasPlusSuppressInput) canvasMenuCollect(ui, element, canvasPlusRectNow, canvasPlusData);\n'
           '        if (canvasMenu != null && canvasMenu.modal != null && canvasInteractionVisible(canvasInteractionNodes.get(canvasMenu.modal))\n'
           '            && !canvasMenuWithin(element.id, canvasMenu.modal))\n'
           '            canvasPlusSuppressInput = true;\n'
           '        ' + target)
    target = 'if (canvasPlusSuppressInput || canvasPlusReadOnlySlider) ui.inputEnabled = canvasPlusHadInput;'
    insert(target, 'canvasMenuRestore(ui, canvasMenuSaved);\n        '
           'if (canvasMenu != null && canvasMenu.focus == element.id && !canvasPlusDisabled) {\n'
           '            var focusBounds = canvasPlusClip == null ? canvasPlusRectNow : canvasPlusIntersect(canvasPlusRectNow, canvasPlusClip);\n'
           '            if (focusBounds.w > 0 && focusBounds.h > 0) {\n'
           '                ui.g.color = 0xff33ccff;\n'
           '                ui.g.drawRect(focusBounds.x, focusBounds.y, focusBounds.w, focusBounds.h, 2);\n'
           '                ui.g.color = canvasPlusPreviousColor;\n'
           '            }\n        }\n        ' + target)
    return source.replace('canvasPlusSuppressInput || canvasPlusField(canvasPlusData, "mouse_filter") == "IGNORE"',
        'canvasPlusSuppressInput || (canvasMenuSaved == null && canvasPlusField(canvasPlusData, "mouse_filter") == "IGNORE")', 1)


def build_armory_canvas_mouse_runtime(source):
    source = build_armory_canvas_gradient_runtime(source)
    marker = "// Armory Canvas Editor mouse filters v1"
    if marker in source:
        return source
    anchor = "canvasInteractionElement(ui, element, canvasPlusRectNow, canvasPlusSuppressInput);"
    if source.count(anchor) != 1:
        raise ValueError("Unsupported Canvas.hx mouse filter hook")
    source = source.replace(anchor, marker + "\n            "
        'canvasPlusSuppressInput = canvasPlusSuppressInput || canvasPlusField(canvasPlusData, "mouse_filter") == "IGNORE";'
        "\n            " + anchor, 1)
    anchor = 'if (canvasPlusField(features, "block_pointer_behind") == true) {'
    if source.count(anchor) != 1:
        raise ValueError("Unsupported Canvas.hx mouse blocker hook")
    begin = 'if (canvasPlusField(data, "click") != null || canvasPlusField(data, "block_pointer_behind") == true) {'
    source = source.replace(begin, begin[:-3] + ' || canvasPlusField(data, "mouse_filter") == "IGNORE") {', 1)
    return source.replace(anchor,
        'var mouseFilter = canvasPlusField(features, "mouse_filter");\n        '
        'if (mouseFilter == "STOP" || (mouseFilter == null && canvasPlusField(features, "block_pointer_behind") == true)) {', 1)


def build_armory_canvas_gradient_runtime(source):
    source = build_armory_canvas_progress_runtime(source)
    marker = "// Armory Canvas Editor gradient modes v2"
    if marker in source:
        return source
    begin = "    static function canvasPlusProgressPaint("
    end = "    static function canvasPlusProgressReadout("
    if source.count(begin) != 1 or source.count(end) != 1 or source.index(begin) >= source.index(end):
        raise ValueError("Unsupported Canvas.hx gradient renderer")
    return (source[:source.index(begin)] + "    " + marker + "\n" +
            _ARMORY_PROGRESS_GRADIENT.strip("\n") + "\n\n" + source[source.index(end):])


def build_armory_canvas_progress_runtime(source):
    source = build_armory_canvas_appearance(source)
    marker = "// Armory Canvas Editor progress controls v1"
    if marker in source:
        return source

    def replace(anchor, value):
        nonlocal source
        if source.count(anchor) != 1:
            raise ValueError(f"Unsupported Canvas.hx progress hook {anchor!r}")
        source = source.replace(anchor, value, 1)

    replace("static function canvasPlusProgressReadout(", marker + "\n" + _ARMORY_PROGRESS_GRADIENT
            + "\n    static function canvasPlusProgressReadout(")
    replace('var click = canvasPlusField(features, "click");',
            """var click = canvasPlusField(features, "click");
        if (element.type == Slider && canvasPlusField(features, "interactible") == false
            || element.type == CProgressBar && canvasPlusField(features, "interactible") != true) click = null;""")
    replace("if (canvasPlusSuppressInput) ui.inputEnabled = false;",
            """var canvasPlusReadOnlySlider = element.type == Slider && canvasPlusField(canvasPlusData, "interactible") == false;
        if (canvasPlusSuppressInput || canvasPlusReadOnlySlider) ui.inputEnabled = false;""")
    replace("if (canvasPlusSuppressInput) ui.inputEnabled = canvasPlusHadInput;",
            "if (canvasPlusSuppressInput || canvasPlusReadOnlySlider) ui.inputEnabled = canvasPlusHadInput;")
    replace("var oldValue = canvasPlusState.sliders.get(element.id);",
            """var interactive = canvasPlusField(data, "interactible") != false;
                    var initial = min + span * canvasPlusNumber(data, "slider_initial", .5);
                    var oldValue = interactive ? canvasPlusState.sliders.get(element.id) : initial;""")
    replace("if (canvasPlusDisabled || canvasPlusSuppressInput) ui.tabPressed = false;",
            "if (canvasPlusDisabled || canvasPlusSuppressInput || canvasPlusReadOnlySlider) ui.tabPressed = false;")
    replace("if (canvasPlusDisabled || canvasPlusSuppressInput) ui.tabPressed = canvasPlusTabPressed;",
            "if (canvasPlusDisabled || canvasPlusSuppressInput || canvasPlusReadOnlySlider) ui.tabPressed = canvasPlusTabPressed;")
    replace("var dragging = !disabled && ui.enabled", "var dragging = interactive && !disabled && ui.enabled")
    replace("else if (hoverBar) fill = hover;", "else if (interactive && hoverBar) fill = hover;")
    replace("""ui.g.color = base;
                    canvasPlusRoundRect(ui.g, rect, radius, true);
                    if (ratio > 0) {
                        ui.g.color = fill;
                        canvasPlusRoundRect(ui.g, canvasPlusRect(rect.x, rect.y, rect.w * ratio, rect.h), radius, true);
                    }""",
            """canvasPlusProgressFill(ui.g, rect, rect.w, radius, base, data, "element_color");
                    if (ratio > 0)
                        canvasPlusProgressFill(ui.g, rect, rect.w * ratio, radius, fill, data, "color_progress");""")
    replace("var ratio = Math.max(0, Math.min(1, element.progress_at / Math.max(1, element.progress_total)));",
            """var value: Float = element.progress_at;
                    if (element.type == CProgressBar && canvasPlusField(data, "interactible") == true) {
                        var total = Math.max(1, element.progress_total);
                        var active = !disabled && ui.enabled && ui.inputEnabled && (ui.inputDown || ui.inputReleased)
                            && canvasPlusContains(rect, ui.inputStartedX, ui.inputStartedY);
                        if (canvasPlusState.sliders.exists(element.id)) value = canvasPlusState.sliders.get(element.id);
                        if (active) {
                            var u = (ui.inputX - rect.x) / Math.max(1, rect.w) - .5;
                            var v = .5 - (ui.inputY - rect.y) / Math.max(1, rect.h);
                            if (u * u + v * v >= .0009) {
                                var fraction = Math.atan2(u, v) / (2 * Math.PI);
                                if (fraction < 0) fraction += 1;
                                var next = Math.round(fraction * total);
                                if (next != value) {
                                    value = next;
                                    canvasPlusState.sliders.set(element.id, value);
                                    h.nest(element.id).value = value;
                                    canvasPlusEvent(element);
                                }
                            }
                        }
                    }
                    var ratio = Math.max(0, Math.min(1, value / Math.max(1, element.progress_total)));""")
    replace("canvasPlusProgressReadout(ratio, element.progress_at, showPercentage,",
            "canvasPlusProgressReadout(ratio, value, showPercentage,")
    replace("ui.g.fillRect(rect.x, rect.y, rect.w, rect.h);\n\t\t\t\t\t\tif (ratio > 0)",
            'canvasPlusProgressFill(ui.g, rect, rect.w, radius, base, data, "element_color");'
            "\n\t\t\t\t\t\tif (ratio > 0)")
    replace("ui.g.fillRect(rect.x, rect.y, rect.w * ratio, rect.h);",
            'canvasPlusProgressFill(ui.g, rect, rect.w * ratio, radius, fill, data, "color_progress");')
    replace("var ax = x + rx * ca, ay = y + ry * sa;",
            """ui.g.color = canvasPlusProgressPaint(data, pass == 0 ? "element_color" : "color_progress",
                                    pass == 0 ? base : fill, (ca + cb) * .25 + .5, (sa + sb) * .25 + .5);
                                var ax = x + rx * ca, ay = y + ry * sa;""")
    return source


_ARMORY_PROGRESS_GRADIENT = r'''
    static function canvasPlusProgressPaint(data: Dynamic, key: String, solid: Int, u: Float, v: Float): Int {
        var colors: Array<Dynamic> = cast canvasPlusField(canvasPlusField(data, "gradients"), key);
        if (colors == null || colors.length < 3) return solid;
        var a: Int = colors[0], b: Int = colors[1], angle: Float = colors[2];
        var kind: Int = colors.length >= 7 ? colors[3] : 0;
        var x: Float = u - (colors.length >= 7 ? colors[4] : .5);
        var y: Float = v - (colors.length >= 7 ? colors[5] : .5);
        var dx = Math.cos(angle), dy = Math.sin(angle);
        var along = x * dx + y * dy, across = y * dx - x * dy;
        var distance: Float = colors.length >= 7 ? colors[6] : 0;
        if (distance <= 0) distance = kind == 0 ? Math.abs(dx) + Math.abs(dy) : .5;
        var scale: Float = colors.length >= 10 ? colors[7] : 1;
        scale = Math.max(.01, scale);
        distance *= scale;
        var factor = switch (kind) {
            case 1: Math.abs(along) / distance;
            case 2: Math.sqrt(along * along + across * across) / distance;
            case 3: (Math.abs(along) + Math.abs(across)) / distance;
            case 4: var turn = Math.atan2(across, along) / (2 * Math.PI); (turn - Math.floor(turn)) / scale;
            case 5: Math.max(Math.abs(along), Math.abs(across)) / distance;
            default: .5 + along / distance;
        };
        factor = Math.max(0, Math.min(1, factor));
        if (factor <= 0) return a;
        if (factor >= 1) return b;
        var interpolation: Int = colors.length >= 10 ? colors[8] : 0;
        var stops: Array<Dynamic> = [{p: 0., color: a}, {p: 1., color: b}];
        var extra: Array<Dynamic> = colors.length >= 10 ? cast colors[9] : null;
        if (extra != null) {
            for (entry in extra) stops.push({p: entry[0], color: entry[1]});
            stops.sort(function(x, y) return x.p < y.p ? -1 : x.p > y.p ? 1 : 0);
        }
        var right = 1;
        while (right < stops.length - 1 && stops[right].p <= factor) right++;
        var left = right - 1;
        var lowerColor: Int = stops[left].color, upperColor: Int = stops[right].color;
        if (interpolation == 1) return lowerColor;
        var t: Float = (factor - stops[left].p) / Math.max(.000001, stops[right].p - stops[left].p);
        if (interpolation == 2) t = t * t * (3 - 2 * t);
        var previous: Int = left > 0 ? stops[left - 1].color : 0;
        var next: Int = right + 1 < stops.length ? stops[right + 1].color : 0;
        var result = 0;
        for (shift in [0, 8, 16, 24]) {
            var first = (lowerColor >>> shift) & 255;
            var last = (upperColor >>> shift) & 255;
            var channel = first + (last - first) * t;
            if (interpolation == 3) {
                var p = left > 0 ? (previous >>> shift) & 255 : 2 * first - last;
                var q = right + 1 < stops.length ? (next >>> shift) & 255 : 2 * last - first;
                var u = 1 - t, t2 = t * t, t3 = t2 * t;
                channel = (p * u * u * u + first * (3 * t3 - 6 * t2 + 4)
                    + last * (-3 * t3 + 3 * t2 + 3 * t + 1) + q * t3) / 6;
            }
            result |= Math.round(Math.max(0, Math.min(255, channel))) << shift;
        }
        return result;
    }

    static function canvasPlusProgressFill(g: kha.graphics2.Graphics, rect: CanvasPlusRect, width: Float,
            radius: Float, solid: Int, data: Dynamic, key: String) {
        g.color = solid;
        if (canvasPlusField(canvasPlusField(data, "gradients"), key) == null) {
            canvasPlusRoundRect(g, canvasPlusRect(rect.x, rect.y, width, rect.h), radius, true);
            return;
        }
        var stops: Array<Dynamic> = cast canvasPlusField(canvasPlusField(data, "gradients"), key);
        var angle: Float = stops[2];
        var r = Math.max(0, Math.min(radius, Math.min(rect.h, width) / 2));
        var kind: Int = stops.length >= 7 ? stops[3] : 0;
        var columns = kind >= 2 || Math.abs(Math.cos(angle)) > .001 || r > 0 ? 32 : 1;
        var rows = kind >= 2 || Math.abs(Math.sin(angle)) > .001 ? 24 : 1;
        if (columns > 1 && rows > 1) rows = 12;
        for (i in 0...columns) {
            var x = (i + .5) * width / columns;
            var edge = Math.max(0, r - Math.min(x, width - x));
            var inset = r - Math.sqrt(Math.max(0, r * r - edge * edge));
            var height = rect.h - 2 * inset;
            for (j in 0...rows) {
                var y = inset + (j + .5) * height / rows;
                g.color = canvasPlusProgressPaint(data, key, solid, x / Math.max(1, rect.w), y / Math.max(1, rect.h));
                g.fillRect(rect.x + i * width / columns, rect.y + inset + j * height / rows,
                    width / columns, height / rows);
            }
        }
    }
'''


def build_armory_canvas_appearance(source):
    source = build_armory_canvas_base_runtime(source)
    marker = "// Armory Canvas Editor appearance v1"
    if marker in source:
        return source

    def replace(anchor, updated):
        nonlocal source
        if source.count(anchor) != 1:
            raise ValueError(f"Unsupported Canvas.hx appearance hook {anchor!r}")
        source = source.replace(anchor, updated, 1)

    replace("var canvasPlusHandled = canvasPlusDrawSpecial(",
            marker + '\n\t\tvar canvasPlusOpacity = Math.max(0, Math.min(1, canvasPlusNumber(canvasPlusData, "opacity", 1)));'
            "\n\t\tif (canvasPlusOpacity != 1) ui.g.pushOpacity(ui.g.opacity * canvasPlusOpacity);"
            "\n\t\tvar canvasPlusHandled = canvasPlusDrawSpecial(")
    replace("if (canvasPlusData != null || canvasPlusHandled) ui.g.color = canvasPlusPreviousColor;",
            "if (canvasPlusOpacity != 1) ui.g.popOpacity();"
            "\n\t\tif (canvasPlusData != null || canvasPlusHandled) ui.g.color = canvasPlusPreviousColor;")
    replace("if (y < rect.h) ui.g.drawString(line, rect.x + x, rect.y + y);", r"""
            if (y < rect.h) {
                var angle = canvasPlusNumber(canvasPlusFeatures(element), "text_rotation", 0.);
                if (angle != 0) ui.g.pushRotation(angle, rect.x + x, rect.y + y + lineHeight);
                ui.g.drawString(line, rect.x + x, rect.y + y);
                if (angle != 0) ui.g.popTransformation();
            }""".lstrip())
    replace('if (canvasPlusField(data, "wrap") == true) {',
            'if (canvasPlusField(data, "wrap") == true || canvasPlusNumber(data, "text_rotation", 0.) != 0) {')
    replace('canvasPlusLabel(ui, element, rect, getText(canvas, element), text, align, true,',
            'canvasPlusLabel(ui, element, rect, getText(canvas, element), text, align, canvasPlusField(data, "wrap") == true,')
    replace('if (element.rotation == null || element.rotation == 0) canvasPlusScissor(ui.g, clip);',
            'if ((element.rotation == null || element.rotation == 0) && canvasPlusNumber(data, "text_rotation", 0.) == 0) canvasPlusScissor(ui.g, clip);')
    replace('var label = element.text == null || element.text == "" ? Math.round(ratio * 100) + "%" : element.text;',
            r"""var caption = element.text == null ? "" : element.text;
                    var percentageSetting = canvasPlusField(data, "progress_show_percentage");
                    var showPercentage = percentageSetting == null ? caption == "" : percentageSetting == true;
                    var readout = canvasPlusProgressReadout(ratio, element.progress_at, showPercentage,
                        canvasPlusField(data, "progress_show_value") == true);
                    var label = canvasPlusProgressInside(data, "progress", caption, readout);""")
    replace("canvasPlusLabel(ui, element, rect, label, text, align, false);\n\t\t\t\t\treturn true;\n\t\t\t\t}\n\t\t\tcase Rectangle",
            """canvasPlusLabel(ui, element, rect, label, text, align, false);
                    canvasPlusProgressOutside(ui, element, rect, data, "progress", caption, readout,
                        getColor(element.color_text, theme.TEXT_COL), align);
                    return true;
                }
            case Rectangle""")
    replace("switches: new Map(),", "switches: new Map(), sliders: new Map(),")
    replace("var switches: Map<Int, Bool>;", "var switches: Map<Int, Bool>; var sliders: Map<Int, Float>;")
    replace("case ProgressBar, CProgressBar:", _ARMORY_PROGRESS_SLIDER + "\n\t\t\tcase ProgressBar, CProgressBar:")
    replace("static function canvasPlusDrawSpecial(", _ARMORY_PROGRESS_LABELS + "\n\tstatic function canvasPlusDrawSpecial(")
    return source


_ARMORY_PROGRESS_LABELS = r'''
    static function canvasPlusProgressReadout(ratio: Float, value: Float, percentage: Bool, showValue: Bool): String {
        return (percentage ? Math.round(ratio * 100) + "%" : "")
            + (showValue ? (percentage ? "  " : "") + Std.string(Math.round(value * 1000000) / 1000000) : "");
    }

    static function canvasPlusProgressInside(data: Dynamic, prefix: String, caption: String, readout: String): String {
        var parts = [];
        if (caption != "" && canvasPlusField(data, prefix + "_text_outside") != true) parts.push(caption);
        if (readout != "" && canvasPlusField(data, prefix + "_value_outside") != true) parts.push(readout);
        return parts.join("  ");
    }

    static function canvasPlusProgressOutside(ui: Zui, element: TElement, rect: CanvasPlusRect, data: Dynamic,
            prefix: String, caption: String, readout: String, color: Int, align: Int) {
        var line = canvasPlusFontSize(ui, element) * 1.3;
        if (canvasPlusField(data, prefix + "_text_outside") == true)
            canvasPlusLabel(ui, element, canvasPlusRect(rect.x, rect.y - line, rect.w, line), caption, color, align, false);
        if (canvasPlusField(data, prefix + "_value_outside") == true)
            canvasPlusLabel(ui, element, canvasPlusRect(rect.x, rect.y + rect.h, rect.w, line), readout, color, align, false);
    }
'''


_ARMORY_PROGRESS_SLIDER = r'''case Slider:
                if (canvasPlusField(data, "slider_style") == "BAR") {
                    var handle = h.nest(element.id);
                    var min = canvasPlusNumber(data, "slider_minimum", 0);
                    var span = Math.max(.000001, canvasPlusNumber(data, "slider_maximum", 100) - min);
                    var step = canvasPlusNumber(data, "slider_step", 0);
                    if (!canvasPlusState.sliders.exists(element.id))
                        canvasPlusState.sliders.set(element.id, min + span * canvasPlusNumber(data, "slider_initial", .5));
                    var oldValue = canvasPlusState.sliders.get(element.id);
                    handle.value = oldValue;
                    var hoverBar = canvasPlusContains(rect, ui.inputX, ui.inputY);
                    var dragging = !disabled && ui.enabled && ui.inputEnabled && (ui.inputDown || ui.inputReleased)
                        && canvasPlusContains(rect, ui.inputStartedX, ui.inputStartedY);
                    if (dragging) {
                        var offset = Math.max(0, Math.min(1, (ui.inputX - rect.x) / Math.max(1, rect.w))) * span;
                        if (step > 0 && offset > 0 && offset < span) offset = Math.min(span, Math.round(offset / step) * step);
                        handle.value = min + offset;
                    }
                    handle.changed = handle.value != oldValue;
                    if (handle.changed) {
                        canvasPlusState.sliders.set(element.id, handle.value);
                        canvasPlusEvent(element);
                    }
                    var ratio = Math.max(0, Math.min(1, (handle.value - min) / span));
                    var fill = getColor(element.color_progress, theme.ACCENT_COL);
                    if (disabled) fill = canvasPlusGrey(fill);
                    else if (dragging) fill = pressed;
                    else if (hoverBar) fill = hover;
                    ui.g.color = base;
                    canvasPlusRoundRect(ui.g, rect, radius, true);
                    if (ratio > 0) {
                        ui.g.color = fill;
                        canvasPlusRoundRect(ui.g, canvasPlusRect(rect.x, rect.y, rect.w * ratio, rect.h), radius, true);
                    }
                    var caption = element.text == null ? "" : element.text;
                    var settings = canvasPlusField(data, "slider_show_percentage");
                    var readout = canvasPlusProgressReadout(ratio, handle.value, settings != false,
                        canvasPlusField(data, "slider_show_value") == true);
                    canvasPlusLabel(ui, element, rect, canvasPlusProgressInside(data, "slider", caption, readout), text, align, false);
                    canvasPlusProgressOutside(ui, element, rect, data, "slider", caption, readout, text, align);
                    return true;
                }
'''


def build_armory_canvas_base_runtime(source):
    source = source.replace("return e.text;", 'return e.text == null || e.text == "" ? e.name : e.text;')
    if _ARMORY_RUNTIME_MARKER in source:
        return install_canvas_interactions(source)
    for version, length, digest in (
        ('6', 35271, '6fd90ed1b4370df122d3ebd3eafa3b7771e4176591b5eca9bab31a95a1ed53c1'),
        ('5', 30015, '4700031fbc485cce590b7fefdd8b2b4fe315210ea98d9025e0ac5d7a2bb3ed04'),
        ('4', 30015, '4700031fbc485cce590b7fefdd8b2b4fe315210ea98d9025e0ac5d7a2bb3ed04'),
        ('3', 30469, '0028e96d6f549cc860eca92896d2f9f1f8f274fe8bbdc2f9ecfddf8ddfdced49'),
        ('1', 28850, '05ac38e2a814eebb8e75fc3b4e7bc9c094ae44714a40e42842acb15cedae2aa7'),
        ('2', 29386, '55598b70dea5850db79ef54ed1aa700428e2cfa23a6c636aec3516c4c7edbc86'),
    ):
        old_marker = _ARMORY_RUNTIME_MARKER[:-1] + version
        if old_marker not in source:
            continue
        import hashlib
        start = source.index(old_marker) + len(old_marker) + 1
        end = start + length
        if hashlib.sha256(source[start:end].encode()).hexdigest() != digest:
            raise ValueError("The installed runtime has local edits inside its feature block")
        return install_canvas_interactions(source[:start].replace(old_marker, _ARMORY_RUNTIME_MARKER)
                                           + _ARMORY_RUNTIME_MEMBERS + update_runtime_rotation_scope(source[end:]))
    stock = 'static function layoutGroupCells(' not in source

    def insert(anchor, content, *, first=False):
        nonlocal source
        if anchor not in source or (not first and source.count(anchor) != 1):
            raise ValueError("This Canvas.hx has a different render structure. No SDK files were edited.")
        source = source.replace(anchor, content, 1)

    insert('\t\tui.g = g;', '\t\tui.g = g;\n\t\tcanvasPlusBegin(ui, canvas, ' + str(stock).lower() + ');')
    insert('\t\tpx += anchorOffset[0];', r"""
		var canvasPlusBox = canvasPlusLayout == null ? null : canvasPlusLayout.get(element.id);
		if (canvasPlusBox != null) {
			var canvasPlusResolved = Reflect.copy(element);
			canvasPlusResolved.x = canvasPlusBox.x;
			canvasPlusResolved.y = canvasPlusBox.y;
			canvasPlusResolved.width = canvasPlusBox.width;
			canvasPlusResolved.height = canvasPlusBox.height;
			element = canvasPlusResolved;
			anchorOffset = [canvasPlusBox.ax * canvasPlusRenderScale, canvasPlusBox.ay * canvasPlusRenderScale];
		}
		px += anchorOffset[0];""".lstrip('\n'))
    insert('\t\tswitch (element.type) {', r"""
		var canvasPlusRectNow = canvasPlusRect(ui._x, ui._y, ui._w, scaled(element.height));
		var canvasPlusData = canvasPlusFeatures(element);
		var canvasPlusDisabled = canvasPlusField(canvasPlusData, "disabled") == true;
		var canvasPlusWasEnabled = ui.enabled;
		var canvasPlusSelectColor = ui.t.ACCENT_SELECT_COL;
		var canvasPlusHadInput = ui.inputEnabled;
		var canvasPlusTabPressed = ui.tabPressed;
		var canvasPlusSuppressInput = canvasPlusState != null && canvasPlusState.dragId != null
			|| !canvasPlusContains(canvasPlusClip, ui.inputX, ui.inputY)
			|| ((ui.inputDown || ui.inputReleased)
				&& !canvasPlusContains(canvasPlusClip, ui.inputStartedX, ui.inputStartedY));
		if (canvasPlusDisabled) {
			ui.enabled = false;
			if (element.type == Slider || element.type == Check || element.type == Radio) {
				var handle = h.nest(element.id);
				if (element.type == Slider) {
					if (ui.scrollHandle == handle) {
						ui.scrollHandle = null;
						ui.isScrolling = false;
					}
					if (ui.textSelectedHandle == handle) ui.deselectText();
					if (ui.submitTextHandle == handle) ui.submitTextHandle = null;
				}
				var grey = Reflect.copy(element);
				grey.color = canvasPlusGrey(getColor(element.color, ui.t.BUTTON_COL));
				grey.color_text = canvasPlusGrey(getColor(element.color_text, ui.t.TEXT_COL));
				grey.color_hover = grey.color;
				ui.t.ACCENT_SELECT_COL = canvasPlusGrey(ui.t.ACCENT_SELECT_COL);
				element = grey;
			}
		}
		if (canvasPlusSuppressInput) ui.inputEnabled = false;
		if (canvasPlusDisabled || canvasPlusSuppressInput) ui.tabPressed = false;
		var canvasPlusPreviousColor = ui.g.color;
		var canvasPlusOldHeight = ui.t.ELEMENT_H;
		var canvasPlusOldButtonHeight = ui.t.BUTTON_H;
		var canvasPlusOldOffset = ui.buttonOffsetY;
		var canvasPlusFit = canvasPlusBox != null && canvasPlusBox.managed && element.type != Text && element.type != TextArea;
		if (canvasPlusFit) {
			ui.t.ELEMENT_H = element.height;
			ui.t.BUTTON_H = element.height;
			ui.buttonOffsetY = 0;
		}
		var canvasPlusHandle = element.event != null && element.event != ""
			&& (element.type == Check || element.type == Radio || element.type == Slider)
			? h.nest(element.id) : null;
		var canvasPlusOldSelected = canvasPlusHandle == null ? false : canvasPlusHandle.selected;
		var canvasPlusOldValue = canvasPlusHandle == null ? 0.0 : canvasPlusHandle.value;
		var canvasPlusOldPosition = canvasPlusHandle == null ? 0 : canvasPlusHandle.position;
		var canvasPlusHandled = canvasPlusDrawSpecial(ui, canvas, element, canvasPlusRectNow, canvasPlusData, canvasPlusDisabled);
		if (!canvasPlusHandled) switch (element.type) {""".lstrip('\n'), first=True)
    insert('\t\tui.ops.font = font;', r"""
		if (!canvasPlusHandled && !canvasPlusDisabled && !canvasPlusSuppressInput && canvasPlusHandle != null
			&& (canvasPlusHandle.selected != canvasPlusOldSelected || canvasPlusHandle.value != canvasPlusOldValue
				|| canvasPlusHandle.position != canvasPlusOldPosition)) canvasPlusEvent(element);
		if (canvasPlusDisabled) {
			ui.enabled = canvasPlusWasEnabled;
			ui.t.ACCENT_SELECT_COL = canvasPlusSelectColor;
		}
		if (canvasPlusSuppressInput) ui.inputEnabled = canvasPlusHadInput;
		if (canvasPlusDisabled || canvasPlusSuppressInput) ui.tabPressed = canvasPlusTabPressed;
		if (canvasPlusData != null || canvasPlusHandled) ui.g.color = canvasPlusPreviousColor;
		if (canvasPlusFit) {
			ui.t.ELEMENT_H = canvasPlusOldHeight;
			ui.t.BUTTON_H = canvasPlusOldButtonHeight;
			ui.buttonOffsetY = canvasPlusOldOffset;
		}
		ui.ops.font = font;""".lstrip('\n'))
    insert('\t\tif (element.children != null) {', r"""
		var canvasPlusScrollScope = canvasPlusOverflow != null && canvasPlusOverflow.exists(element.id);
		var canvasPlusParentClip = canvasPlusClip;
		var canvasPlusCanDrawChildren = true;
		if (canvasPlusScrollScope) {
			if (rotated) ui.g.popTransformation();
			var scroll = canvasPlusScroll(ui, element, canvasPlusRectNow, false);
			px -= scroll.offset[0];
			py -= scroll.offset[1];
			canvasPlusClip = canvasPlusIntersect(canvasPlusClip,
				canvasPlusIntersect(canvasPlusRectNow, canvasPlusRect(0, 0, screenW, screenH)));
			canvasPlusCanDrawChildren = canvasPlusClip.w > 0 && canvasPlusClip.h > 0;
			if (canvasPlusCanDrawChildren) canvasPlusScissor(ui.g, canvasPlusClip);
		}
		if (canvasPlusCanDrawChildren && element.children != null) {""".lstrip('\n'), first=True)
    insert('\t\tif (rotated) ui.g.popTransformation();\n\t}', r"""
		if (canvasPlusScrollScope) {
			if (canvasPlusCanDrawChildren) {
				canvasPlusScroll(ui, element, canvasPlusRectNow, true);
				canvasPlusScissor(ui.g, canvasPlusParentClip);
			}
			canvasPlusClip = canvasPlusParentClip;
		} else if (rotated) ui.g.popTransformation();
	}""".lstrip('\n'))
    insert('class Canvas {', 'class Canvas {\n\n\t' + _ARMORY_RUNTIME_MARKER + '\n' + _ARMORY_RUNTIME_MEMBERS)
    return install_canvas_interactions(update_runtime_rotation_scope(source).rstrip() + '\n\n' + _ARMORY_RUNTIME_TYPES)


class NODE_OT_armory_canvas_install_runtime(Operator, ImportHelper):
    bl_idname = "node.armory_canvas_install_runtime"
    bl_label = "Install Armory Runtime Features"
    bl_description = "Select Canvas.hx from the Armory SDK. A backup is written beside it"
    filter_glob: StringProperty(default='Canvas.hx', options={'HIDDEN'})

    def execute(self, context):
        path = os.path.abspath(bpy.path.abspath(self.filepath))
        if os.path.basename(path).lower() != 'canvas.hx':
            self.report({'ERROR'}, "Select armory/Sources/armory/ui/Canvas.hx in your SDK")
            return {'CANCELLED'}
        try:
            with open(path, encoding='utf-8', newline='') as source:
                original = source.read()
            normalized = original.replace('\r\n', '\n')
            updated = build_armory_canvas_runtime(normalized)
            if updated == normalized:
                self.report({'INFO'}, "Armory runtime features are already installed")
                return {'FINISHED'}
            backup = path + '.canvas-editor-v7-backup'
            if not os.path.exists(backup):
                _canvas_atomic_write(backup, original)
            else:
                with open(backup, encoding='utf-8') as source:
                    if source.read() != normalized:
                        raise ValueError("An SDK backup already exists with different contents. Reinstall on your current SDK copy.")
            if '\r\n' in original:
                updated = updated.replace('\n', '\r\n')
            _canvas_atomic_write(path, updated)
        except (ValueError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, "Installed. Rebuild your Armory project to use the new canvas features.")
        return {'FINISHED'}


class NODE_PT_armory_canvas_export_and_sync(ArmoryCanvasSidebarPanelBase):
    bl_label = "Armory"
    bl_idname = "NODE_PT_armory_canvas_export_and_sync"
    bl_order = 5
    bl_options = {'DEFAULT_CLOSED'}
    def draw(self, context):
        ntree = self.get_tree_or_warn(context, self.layout)
        if not ntree:
            return
        layout = self.layout
        layout.prop(ntree, "export_filepath", text="Target")
        layout.prop(ntree, "auto_save_on_play")
        layout.prop(ntree, "export_guide_layers", toggle=True)
        row = layout.row(align=True)
        save_label = "Export *" if (ntree.is_dirty and ntree.export_filepath) else "Export"
        op = row.operator("node.export_armory_canvas", text=save_label, icon='EXPORT')
        op.force_delay = False
        op_as = row.operator("node.export_armory_canvas", text="", icon='FILE_FOLDER')
        op_as.force_dialog = True
        layout.operator("node.export_armory_canvas", text="Validate and Export", icon='CHECKMARK').strict = True
        layout.operator("node.import_armory_canvas", text="Load", icon='IMPORT')
        layout.operator("node.armory_canvas_generate_events", icon='FILE_SCRIPT')
        layout.operator("node.armory_canvas_install_runtime", icon='TOOL_SETTINGS')

# -------------------------------------------------------------------------
# 8. Registration
# -------------------------------------------------------------------------
class NODE_OT_armory_canvas_reset_overrides(Operator):
    bl_idname = "node.armory_canvas_reset_overrides"
    bl_label = "Reset Orientation Overrides"
    bl_description = "Clear all overrides for this orientation so they inherit Base"
    bl_options = {'UNDO', 'INTERNAL'}

    orientation: EnumProperty(items=[
        ('PORTRAIT', "Portrait", ""), ('LANDSCAPE', "Landscape", ""),
    ], options={'SKIP_SAVE'})

    def execute(self, context):
        node = getattr(context, 'canvas_element', None)
        if not isinstance(node, ArmoryCanvasNodeBase) or not node.id_data.is_editable:
            return {'CANCELLED'}
        prefix = f'responsive_{self.orientation.lower()}_'
        for field in _RESPONSIVE_FIELDS:
            node.property_unset(prefix + field)
            if field in _RESPONSIVE_VECTORS:
                node.property_unset(prefix + field + '_enabled')
        mark_tree_dirty(node, context)
        if context.area is not None:
            context.area.tag_redraw()
        return {'FINISHED'}


classes = (
    NODE_OT_armory_canvas_reset_overrides,
    ArmoryCanvasClickTarget,
    ArmoryCanvasClickBehavior,
    ArmoryCanvasSizePreset,
    ArmoryCanvasTree,
    ArmoryCanvasSocket,
    ArmoryCanvasEmptyNode,
    ArmoryCanvasTextNode,
    ArmoryCanvasImageNode,
    ArmoryCanvasButtonNode,
    ArmoryCanvasCheckNode,
    ArmoryCanvasRadioNode,
    ArmoryCanvasTextInputNode,
    ArmoryCanvasTextAreaNode,
    ArmoryCanvasKeyInputNode,
    ArmoryCanvasComboBoxNode,
    ArmoryCanvasSliderNode,
    ArmoryCanvasRectNode,
    ArmoryCanvasFilledRectNode,
    ArmoryCanvasCircleNode,
    ArmoryCanvasFilledCircleNode,
    ArmoryCanvasTriangleNode,
    ArmoryCanvasFilledTriangleNode,
    ArmoryCanvasProgressNode,
    ArmoryCanvasCProgressNode,
    UI_OT_canvas_web_image,
    UI_OT_select_asset,
    NODE_OT_armory_canvas_preview_scroll,
    NODE_OT_armory_canvas_marquee,
    NODE_OT_armory_canvas_frame,
    NODE_OT_armory_canvas_toggle_selected_outline,
    NODE_OT_armory_canvas_align_selection,
    NODE_OT_armory_canvas_simulate,
    NODE_OT_armory_canvas_save_prefab,
    NODE_OT_armory_canvas_place_prefab,
    NODE_OT_armory_canvas_refresh_component,
    NODE_OT_armory_canvas_generate_events,
    NODE_OT_armory_canvas_install_runtime,
    NODE_OT_armory_canvas_gradient_stops,
    NODE_OT_armory_canvas_gradient_tool,
    NODE_OT_armory_canvas_gizmo,
    NODE_OT_armory_canvas_properties_clipboard,
    NODE_MT_armory_canvas_copy_properties,
    NODE_OT_armory_canvas_toggle_selection,
    NODE_OT_armory_canvas_toggle_group_lock,
    NODE_OT_armory_canvas_visibility,
    NODE_OT_armory_canvas_interaction_target,
    NODE_OT_armory_canvas_edit_click_behaviors,
    NODE_OT_armory_canvas_selected_locks,
    NODE_OT_armory_canvas_bulk_locks,
    NODE_OT_armory_canvas_delete_groups,
    NODE_MT_armory_canvas_outliner_actions,
    NODE_OT_armory_canvas_branch_restriction,
    NODE_UL_armory_canvas_elements,
    NODE_OT_armory_canvas_hierarchy_levels,
    NODE_OT_armory_canvas_hierarchy_popup,
    NODE_OT_armory_canvas_fit_stretch,
    NODE_OT_armory_canvas_align_element,
    NODE_OT_armory_canvas_anchor_preset,
    NODE_PT_armory_canvas_anchor_presets,
    NODE_OT_armory_canvas_move_element,
    NODE_OT_armory_canvas_element_popup,
    NODE_OT_armory_canvas_edit_label,
    NODE_MT_armory_canvas_parent,
    NODE_OT_armory_canvas_parent_menu,
    NODE_OT_armory_canvas_duplicate_hierarchy,
    NODE_OT_armory_canvas_transform_selected,
    NODE_OT_armory_canvas_group_selected,
    NODE_OT_armory_canvas_parent_selected,
    NODE_OT_armory_canvas_unparent,
    NODE_OT_armory_canvas_add_element,
    NODE_OT_import_armory_canvas,
    NODE_OT_export_armory_canvas,
    ARMORY_MT_add_containers,
    ARMORY_MT_add_windows,
    ARMORY_MT_add_buttons,
    ARMORY_MT_add_inputs,
    ARMORY_MT_add_shapes,
    ARMORY_MT_add_display,
    ARMORY_MT_add_progress,
    NODE_PT_armory_canvas_header_view,
    NODE_PT_armory_canvas_header_snapping,
    NODE_PT_armory_canvas_header_align,
    NODE_PT_armory_canvas_add_elements,
    NODE_OT_armory_canvas_apply_size,
    NODE_OT_armory_canvas_custom_size,
    NODE_OT_armory_canvas_save_size,
    NODE_OT_armory_canvas_open_preset_folder,
    NODE_OT_armory_canvas_size_picker,
    NODE_OT_armory_canvas_quick_preset,
    NODE_OT_armory_canvas_preview_resolution,
    NODE_OT_armory_canvas_search_parent,
    NODE_PT_armory_canvas_settings_popup,
    NODE_PT_armory_canvas_settings,
    NODE_OT_armory_theme_font_open,
    NODE_OT_armory_theme_action,
    NODE_PT_armory_canvas_themes,
    NODE_PT_armory_canvas_theme_popup,
    NODE_PT_armory_canvas_outliner_hierarchy,
    NODE_PT_armory_canvas_selection,
    NODE_PT_armory_canvas_element_properties,
    NODE_PT_armory_canvas_viewport_and_grid,
    NODE_PT_armory_canvas_viewport_gizmos_nodes,
    NODE_PT_armory_canvas_grid_and_snapping,
    NODE_PT_armory_canvas_export_and_sync,
)

addon_keymaps = []

def draw_add_menu(self, context):
    if context.space_data.tree_type == 'ArmoryCanvasTreeType':
        layout = self.layout
        for menu_idname, (label, icon, _) in ELEMENT_GROUPS.items():
            layout.menu(menu_idname, text=label, icon=icon)

def register():
    global _draw_handler
    for cls in classes:
        bpy.utils.register_class(cls)
    migrate_loaded_canvas_layers(None)
    bpy.app.handlers.load_post.append(migrate_loaded_canvas_layers)
    bpy.types.NODE_HT_header.append(draw_canvas_simulation_header)
    bpy.types.NODE_MT_add.append(draw_add_menu)

    if _draw_handler is None:
        _draw_handler = bpy.types.SpaceNodeEditor.draw_handler_add(
            draw_armory_canvas_callback, (), 'WINDOW', 'POST_PIXEL'
        )

    if on_blend_save_pre not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(on_blend_save_pre)
    if on_depsgraph_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(on_depsgraph_update)

    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if reset_canvas_caches not in handlers:
            handlers.append(reset_canvas_caches)

    wm = bpy.context.window_manager
    kc = wm.keyconfigs.addon
    if kc:
        # Match Blender's keyframe-jump keymap so the canvas operator's poll
        # can take precedence here and leave animation shortcuts available elsewhere.
        frames = kc.keymaps.new(name='Frames', space_type='EMPTY', region_type='WINDOW')
        for key, shift, direction in (
            ('UP_ARROW', False, 'UP'), ('DOWN_ARROW', False, 'DOWN'),
            ('UP_ARROW', True, 'FRONT'), ('DOWN_ARROW', True, 'BACK'),
        ):
            kmi = frames.keymap_items.new("node.armory_canvas_move_element", key, 'PRESS', shift=shift, head=True)
            kmi.properties.direction = direction
            addon_keymaps.append((frames, kmi))

        km = kc.keymaps.new(name='Node Editor', space_type='NODE_EDITOR')
        for key, expand in (('NUMPAD_PLUS', True), ('NUMPAD_MINUS', False),
                            ('EQUAL', True), ('MINUS', False)):
            kmi = km.keymap_items.new("node.armory_canvas_hierarchy_levels", key, 'PRESS', shift=True, head=True)
            kmi.properties.expand = expand
            addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("node.armory_canvas_toggle_selected_outline", 'Y', 'PRESS', head=True)
        addon_keymaps.append((km, kmi))
        for key, action in (('C', 'COPY'), ('V', 'PASTE')):
            kmi = km.keymap_items.new("node.armory_canvas_properties_clipboard", key, 'PRESS',
                                      ctrl=True, shift=True, head=True)
            kmi.properties.action = action
            addon_keymaps.append((km, kmi))
        for key, selected in (('HOME', False), ('NUMPAD_PERIOD', True)):
            kmi = km.keymap_items.new("node.armory_canvas_frame", key, 'PRESS', head=True)
            kmi.properties.selected = selected
            addon_keymaps.append((km, kmi))
        for shortcut, action in (('H', 'MENU'), ('ESC', 'RESTORE')):
            kmi = km.keymap_items.new("node.armory_canvas_visibility", shortcut, 'PRESS', head=True)
            kmi.properties.action = action
            addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("node.armory_canvas_hierarchy_popup", 'O', 'PRESS', head=True)
        addon_keymaps.append((km, kmi))
        for shift, action in ((False, 'MENU'), (True, 'UNLOCK')):
            kmi = km.keymap_items.new("node.armory_canvas_selected_locks", 'L', 'PRESS', shift=shift, head=True)
            kmi.properties.action = action
            addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("node.armory_canvas_marquee", 'B', 'PRESS', head=True)
        addon_keymaps.append((km, kmi))
        for key in ('WHEELUPMOUSE', 'WHEELDOWNMOUSE'):
            for shift in (False, True):
                kmi = km.keymap_items.new("node.armory_canvas_preview_scroll", key, 'PRESS', shift=shift, head=True)
                addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("wm.call_panel", 'J', 'PRESS', head=True)
        kmi.properties.name = "NODE_PT_armory_canvas_settings_popup"
        kmi.properties.keep_open = True
        addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("wm.call_panel", 'U', 'PRESS', head=True)
        kmi.properties.name = "NODE_PT_armory_canvas_theme_popup"
        kmi.properties.keep_open = True
        addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("wm.call_panel", 'A', 'PRESS', alt=True, head=True)
        kmi.properties.name = "NODE_PT_armory_canvas_anchor_presets"
        addon_keymaps.append((km, kmi))
        for key, rename in (('ONE', True), ('TWO', False)):
            edit_key = km.keymap_items.new("node.armory_canvas_edit_label", key, 'PRESS', head=True)
            edit_key.properties.rename = rename
            addon_keymaps.append((km, edit_key))
        kmi = km.keymap_items.new("node.armory_canvas_element_popup", 'E', 'PRESS', head=True)
        addon_keymaps.append((km, kmi))
        for shift in (False, True):
            kmi = km.keymap_items.new("node.armory_canvas_gizmo", 'LEFTMOUSE', 'PRESS', shift=shift)
            addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("node.armory_canvas_gizmo", 'LEFTMOUSE', 'PRESS', ctrl=True, alt=True, head=True)
        addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("node.armory_canvas_gizmo", 'LEFTMOUSE', 'DOUBLE_CLICK', head=True)
        addon_keymaps.append((km, kmi))
        for key, operation in (('G', 'MOVE'), ('R', 'ROTATE'), ('S', 'SCALE')):
            kmi = km.keymap_items.new("node.armory_canvas_transform_selected", key, 'PRESS')
            kmi.properties.operation = operation
            addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("node.armory_canvas_parent_menu", 'P', 'PRESS', ctrl=True)
        addon_keymaps.append((km, kmi))
        kmi = km.keymap_items.new("node.armory_canvas_duplicate_hierarchy", 'D', 'PRESS', shift=True, head=True)
        addon_keymaps.append((km, kmi))

def unregister():
    _canvas_outline_taps.clear()
    _canvas_parent_search_items.clear()
    canvas_gradient_texture.cache_clear()
    _canvas_gradient_tools.clear()
    _canvas_hierarchy_rename.clear()
    _canvas_hierarchy_rename_focus.clear()
    if migrate_loaded_canvas_layers in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(migrate_loaded_canvas_layers)
    _canvas_visibility_isolation.clear()
    _canvas_artboard_edits.clear()
    global _PACKED_FONT_DIRECTORY
    for font_path in _BLF_FONT_CACHE:
        blf.unload(font_path)
    _BLF_FONT_CACHE.clear()
    _PACKED_BLF_FONTS.clear()
    canvas_text_dimensions.cache_clear()
    if _PACKED_FONT_DIRECTORY is not None:
        _PACKED_FONT_DIRECTORY.cleanup()
        _PACKED_FONT_DIRECTORY = None
    _canvas_simulations.clear()
    reset_canvas_caches()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if reset_canvas_caches in handlers:
            handlers.remove(reset_canvas_caches)
    global _draw_handler
    for km, kmi in addon_keymaps:
        km.keymap_items.remove(kmi)
    addon_keymaps.clear()
    _canvas_guides.clear()
    _canvas_marquees.clear()

    if on_blend_save_pre in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(on_blend_save_pre)
    if on_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(on_depsgraph_update)
    for tree in bpy.data.node_groups:
        if isinstance(tree, ArmoryCanvasTree) and tree.is_editable:
            sync_canvas_node_visibility(tree, restore=True)

    if _draw_handler is not None:
        bpy.types.SpaceNodeEditor.draw_handler_remove(_draw_handler, 'WINDOW')
        _draw_handler = None

    bpy.types.NODE_HT_header.remove(draw_canvas_simulation_header)
    bpy.types.NODE_MT_add.remove(draw_add_menu)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

if __name__ == "__main__":
    register()
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'NODE_EDITOR':
                area.tag_redraw()

def armory_canvas_validate_element_types():
    """Check the element ID mapping against armory.ui.ElementType."""
    expected = {0:'Text', 1:'Image', 2:'Button', 3:'Empty', 6:'Check', 7:'Radio',
                8:'ComboBox', 9:'Slider', 10:'TextInput', 11:'KeyInput',
                12:'FilledRect', 13:'Rect', 14:'FilledCircle', 15:'Circle',
                16:'FilledTriangle', 17:'Triangle', 18:'Progress',
                19:'CProgress', 20:'TextArea'}
    assert set(TYPE_TO_NODE_BL_IDNAME) == set(expected), (set(expected) ^ set(TYPE_TO_NODE_BL_IDNAME))
    return True