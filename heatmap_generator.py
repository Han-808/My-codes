import os
import sys
import random
import math
from typing import List, Dict, Any, Optional

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# =========================
# Utilities: prompts & validation
# =========================

def prompt_int(msg: str, min_val: int = 1, max_val: Optional[int] = None, default: Optional[int] = None) -> int:
    while True:
        try:
            raw = input(f"{msg}" + (f" [default: {default}]" if default is not None else "") + ": ").strip()
            if not raw and default is not None:
                return default
            val = int(raw)
            if val < min_val:
                print(f"❌ Must be >= {min_val}.")
                continue
            if max_val is not None and val > max_val:
                print(f"❌ Must be <= {max_val}.")
                continue
            return val
        except ValueError:
            print("❌ Please enter a valid integer.")

def prompt_choice(title: str, options: List[str], default_idx: int = 0) -> str:
    print(f"\n{title}")
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    while True:
        raw = input(f"Choose [1-{len(options)}] (default {default_idx+1}): ").strip()
        if not raw:
            return options[default_idx]
        try:
            idx = int(raw)
            if 1 <= idx <= len(options):
                return options[idx-1]
        except ValueError:
            pass
        print("❌ Invalid choice, try again.")

def prompt_yes_no(msg: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        raw = input(f"{msg} {suffix}: ").strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"): return True
        if raw in ("n", "no"): return False
        print("❌ Please answer y/n.")

def prompt_nonempty(msg: str, default: Optional[str] = None) -> str:
    while True:
        raw = input(f"{msg}" + (f" [default: {default}]" if default else "") + ": ").strip()
        if raw:
            return raw
        if default is not None:
            return default
        print("❌ Please enter a value.")

# =========================
# Colormaps & font helpers
# =========================

# Custom ES-like colormap (yellow → orange → dark red)
ES_COLOR = LinearSegmentedColormap.from_list("ES_color", ["#FFFFCC", "#F27C00", "#7C0000"], N=8)

def resolve_cmap(choice: str):
    if choice.startswith("ES_color"):
        return ES_COLOR
    try:
        return matplotlib.colormaps[choice]
    except Exception:
        print("⚠️ Unknown colormap, falling back to 'viridis'.")
        return matplotlib.colormaps["viridis"]

def try_load_font(path: str):
    try:
        if not path:
            return None
        if not os.path.exists(path):
            print(f"⚠️ Font not found at {path}. Using default font.")
            return None
        return font_manager.FontProperties(fname=path)
    except Exception as e:
        print(f"⚠️ Could not load font: {e}. Using default font.")
        return None

# =========================
# Data building (same schema as your original)
# =========================

def generate_dataset(attributes: List[List[str]], topics: List[str], values: List[List[Any]]):
    """
    attributes: list (per topic) of attribute names
    topics: list of topic names (same length as attributes)
    values: per topic, per attribute, either:
        - single int/float for FLAT heatmap (1 layer)
        - list of numbers for MULTI heatmap (len == n_layers)
    """
    dicts = []
    for attrs, vals in zip(attributes, values):
        dicts.append(dict(zip(attrs, vals)))
    return [{topic: d} for topic, d in zip(topics, dicts)]

# =========================
# Plotting (kept same logic as your code, but generalized & styled)
# =========================

def _colorbar(fig, norm, cmap, orientation: str):
    from matplotlib.cm import ScalarMappable
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    if orientation == "vertical":
        cax = fig.add_axes([0.90, 0.15, 0.02, 0.7])  # right
        cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    else:
        cax = fig.add_axes([0.10, 0.05, 0.80, 0.03])  # bottom
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    return cb

def plot_heatmap_flat(
    data, title, cmap, max_val=5, *,
    scale=1.0, show_attr_labels=True, show_topic_labels=True,
    edge_on=True, cbar_orientation="vertical",
    font_prop=None, theme="light"
):
    topics = [list(d.keys())[0] for d in data]
    attr_lists = [list(d[t].keys()) for d, t in zip(data, topics)]
    n_rows = len(topics)
    n_cols = max(len(a) for a in attr_lists) if attr_lists else 0

    if n_rows == 0 or n_cols == 0:
        raise ValueError("No topics/attributes to plot.")

    norm = mcolors.Normalize(vmin=0, vmax=max_val)
    text_color = "#EEEEEE" if theme == "dark" else "#222222"
    face_color = "#111111" if theme == "dark" else "#FFFFFF"
    edge_color = "black" if edge_on else "none"

    fig_w = (2.0 * n_cols) * scale
    fig_h = (1.2 * n_rows) * scale
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor(face_color)
    ax.set_facecolor(face_color)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.axis("off")

    for row_idx, category_dict in enumerate(data):
        y = n_rows - 1 - row_idx
        for topic, attributes in category_dict.items():
            # cells
            for col_idx, (attr, val) in enumerate(attributes.items()):
                ax.add_patch(plt.Rectangle((col_idx, y), 1, 1, edgecolor=edge_color, facecolor=cmap(norm(val))))
                if show_attr_labels:
                    kwargs = {"ha":"center","va":"center","fontsize":10,"wrap":True,"color":text_color}
                    if font_prop: kwargs["fontproperties"] = font_prop
                    ax.text(col_idx + 0.5, y + 0.5, attr, **kwargs)
            # topic label
            if show_topic_labels:
                kwargs = {"ha":"right","va":"center","fontsize":12,"color":text_color}
                if font_prop: kwargs["fontproperties"] = font_prop
                ax.text(-0.05, y + 0.5, topic, **kwargs)

    cb = _colorbar( fig, norm, cmap, cbar_orientation )
    cb.ax.set_ylabel(f"Score (0–{max_val})", color=text_color)
    cb.ax.yaxis.set_tick_params(colors=text_color)
    cb.ax.xaxis.set_tick_params(colors=text_color)
    cb.outline.set_edgecolor(text_color)

    kwargs = {"fontsize":14,"color":text_color}
    if font_prop: kwargs["fontproperties"] = font_prop
    plt.suptitle(title, **kwargs)
    if cbar_orientation == "vertical":
        plt.tight_layout(rect=[-0.01, -0.03, 0.88, 0.97])
    else:
        plt.tight_layout(rect=[0.03, 0.10, 0.97, 0.97])
    plt.show()

def plot_heatmap_multi(
    data, title, innerlayers_names, cmap, max_val=5, *,
    scale=1.0, show_attr_labels=True, show_topic_labels=True,
    edge_on=True, cbar_orientation="vertical",
    font_prop=None, theme="light"
):
    topics = [list(d.keys())[0] for d in data]
    attr_lists = [list(d[t].keys()) for d, t in zip(data, topics)]
    n_rows = len(topics)
    n_cols = max(len(a) for a in attr_lists) if attr_lists else 0

    if n_rows == 0 or n_cols == 0:
        raise ValueError("No topics/attributes to plot.")

    norm = mcolors.Normalize(vmin=0, vmax=max_val)
    text_color = "#EEEEEE" if theme == "dark" else "#222222"
    face_color = "#111111" if theme == "dark" else "#FFFFFF"
    edge_color = "black" if edge_on else "none"

    fig_w = (2.6 * n_cols) * scale
    fig_h = (1.5 * n_rows) * scale
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor(face_color)
    ax.set_facecolor(face_color)

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.axis("off")

    # subtitle note
    title_full = title + "\n(Each rectangle subdivided by: " + ", ".join(innerlayers_names) + ")"

    for row_idx, topic in enumerate(topics):
        y = n_rows - 1 - row_idx
        attr_vals = data[row_idx][topic]
        for col_idx, attr in enumerate(attr_lists[row_idx]):
            vals = attr_vals[attr]
            n_layers = len(vals)
            if n_layers == 0:
                raise ValueError(f"Attribute '{attr}' has empty layer values.")
            sub_w = 1.0 / n_layers

            for i, v in enumerate(vals):
                ax.add_patch(
                    plt.Rectangle((col_idx + i * sub_w, y), sub_w, 1, edgecolor="none", facecolor=cmap(norm(v)))
                )
            # border around the whole cell
            ax.add_patch(plt.Rectangle((col_idx, y), 1, 1, edgecolor=edge_color, facecolor="none", linewidth=1))

            if show_attr_labels:
                kwargs = {"ha":"center","va":"center","fontsize":12,"wrap":True,"color":text_color}
                if font_prop: kwargs["fontproperties"] = font_prop
                ax.text(col_idx + 0.5, y + 0.5, attr, **kwargs)

        if show_topic_labels:
            kwargs = {"ha":"right","va":"center","fontsize":14,"color":text_color}
            if font_prop: kwargs["fontproperties"] = font_prop
            ax.text(-0.05, y + 0.5, topic, **kwargs)

    cb = _colorbar( fig, norm, cmap, cbar_orientation )
    cb.ax.set_ylabel(f"Score (0–{max_val})", color=text_color)
    cb.ax.yaxis.set_tick_params(colors=text_color)
    cb.ax.xaxis.set_tick_params(colors=text_color)
    cb.outline.set_edgecolor(text_color)

    kwargs = {"fontsize":14,"color":text_color}
    if font_prop: kwargs["fontproperties"] = font_prop
    plt.suptitle(title_full, **kwargs)

    if cbar_orientation == "vertical":
        plt.tight_layout(rect=[0.03, -0.02, 0.88, 1.02])
    else:
        plt.tight_layout(rect=[0.03, 0.10, 0.97, 1.02])
    plt.show()

# =========================
# Interactive builders
# =========================

def build_topics_and_attributes() -> (List[str], List[List[str]]):
    n_topics = prompt_int("Enter number of topics (rows)", min_val=1, default=3)
    name_topics = prompt_yes_no("Do you want to enter custom topic names?", default=False)

    if name_topics:
        topics = [prompt_nonempty(f"  Topic {i+1} name", default=f"Topic_{i+1}") for i in range(n_topics)]
    else:
        topics = [f"Topic_{i+1}" for i in range(n_topics)]

    per_topic_same = prompt_yes_no("Same attributes for all topics?", default=True)

    attributes_per_topic: List[List[str]] = []
    if per_topic_same:
        n_attrs = prompt_int("Enter number of attributes per topic (columns)", min_val=1, default=4)
        custom_attr_names = prompt_yes_no("Enter custom attribute names?", default=False)
        if custom_attr_names:
            base_attrs = [prompt_nonempty(f"  Attribute {i+1} name", default=f"Attr_{i+1}") for i in range(n_attrs)]
        else:
            base_attrs = [f"Attr_{i+1}" for i in range(n_attrs)]
        attributes_per_topic = [base_attrs[:] for _ in range(n_topics)]
    else:
        for t in topics:
            n_attrs = prompt_int(f"Enter number of attributes for {t}", min_val=1, default=4)
            custom_attr_names = prompt_yes_no(f"  Enter custom attribute names for {t}?", default=False)
            if custom_attr_names:
                attrs = [prompt_nonempty(f"    Attribute {i+1} name", default=f"{t}_Attr_{i+1}") for i in range(n_attrs)]
            else:
                attrs = [f"{t}_Attr_{i+1}" for i in range(n_attrs)]
            attributes_per_topic.append(attrs)

    return topics, attributes_per_topic

def build_values(n_layers: int, topics: List[str], attributes_per_topic: List[List[str]], max_val: int):
    mode = prompt_choice("How do you want to provide values?", ["Auto-generate (random)", "Manual entry"], default_idx=0)
    values = []

    if n_layers == 1:
        # flat values
        for t_idx, t in enumerate(topics):
            row_vals = []
            for a in attributes_per_topic[t_idx]:
                if mode.startswith("Manual"):
                    v = prompt_int(f"  Value for [{t}] / [{a}] (0–{max_val})", min_val=0, max_val=max_val, default=random.randint(0, max_val))
                else:
                    v = random.randint(0, max_val)
                row_vals.append(v)
            values.append(row_vals)
    else:
        # multi-band values
        for t_idx, t in enumerate(topics):
            row_vals = []
            for a in attributes_per_topic[t_idx]:
                if mode.startswith("Manual"):
                    layer_vals = []
                    for l in range(n_layers):
                        v = prompt_int(f"  Layer {l+1} value for [{t}] / [{a}] (0–{max_val})",
                                       min_val=0, max_val=max_val, default=random.randint(0, max_val))
                        layer_vals.append(v)
                else:
                    layer_vals = [random.randint(0, max_val) for _ in range(n_layers)]
                row_vals.append(layer_vals)
            values.append(row_vals)

    return values

def styling_menu() -> Dict[str, Any]:
    cmap_choice = prompt_choice(
        "Choose colormap",
        [
            "viridis", "plasma", "inferno", "magma", "cividis",
            "coolwarm", "Blues", "Greens", "Purples",
            "ES_color (yellow→orange→dark red)"
        ],
        default_idx=0
    )
    theme = prompt_choice("Choose theme", ["light", "dark"], default_idx=0)
    cbar_orientation = prompt_choice("Colorbar orientation", ["vertical", "horizontal"], default_idx=0)
    borders = prompt_yes_no("Show cell borders?", default=True)
    show_attr_labels = prompt_yes_no("Show attribute labels inside cells?", default=True)
    show_topic_labels = prompt_yes_no("Show row (topic) labels on the left?", default=True)

    scale_choice = prompt_choice("Figure size", ["small", "medium", "large"], default_idx=1)
    scale = {"small": 0.9, "medium": 1.2, "large": 1.6}[scale_choice]

    use_custom_font = prompt_yes_no("Use a custom font file (TTF/OTF)?", default=False)
    font_prop = None
    if use_custom_font:
        font_path = input("Enter full path to font file (leave empty to cancel): ").strip()
        font_prop = try_load_font(font_path)

    return dict(
        cmap_choice=cmap_choice,
        theme=theme,
        cbar_orientation=cbar_orientation,
        borders=borders,
        show_attr_labels=show_attr_labels,
        show_topic_labels=show_topic_labels,
        scale=scale,
        font_prop=font_prop
    )

# =========================
# Driver
# =========================

def main():
    print("📊 Interactive 2D Heatmap Builder")
    print("— No file-specific settings. Fully interactive, with validation.\n")

    try:
        topics, attributes_per_topic = build_topics_and_attributes()
        n_layers = prompt_int("How many layers per attribute? (1 = flat; 2+ = multi-band)", min_val=1, default=3)
        default_layer_names = ["Impact", "Urgency", "Underserved_level"]
        if n_layers == 1:
            innerlayers_names = ["Value"]
        else:
            if prompt_yes_no("Use default layer names (Impact, Urgency, Underserved_level)?", default=True) and n_layers <= len(default_layer_names):
                innerlayers_names = default_layer_names[:n_layers]
            else:
                innerlayers_names = [prompt_nonempty(f"  Name for layer {i+1}", default=f"Layer_{i+1}") for i in range(n_layers)]

        max_val = prompt_int("Max score value (affects color scaling)", min_val=1, default=5)

        # Values
        values = build_values(n_layers, topics, attributes_per_topic, max_val)

        # Build dataset (same schema as your original)
        data = generate_dataset(attributes_per_topic, topics, values)

        # Styling
        style = styling_menu()
        cmap = resolve_cmap(style["cmap_choice"])
        title = prompt_nonempty("Title for the heatmap", default="Heatmap")

        # Plot
        if n_layers == 1:
            plot_heatmap_flat(
                data, title, cmap, max_val=max_val,
                scale=style["scale"],
                show_attr_labels=style["show_attr_labels"],
                show_topic_labels=style["show_topic_labels"],
                edge_on=style["borders"],
                cbar_orientation=style["cbar_orientation"],
                font_prop=style["font_prop"],
                theme=style["theme"]
            )
        else:
            plot_heatmap_multi(
                data, title, innerlayers_names, cmap, max_val=max_val,
                scale=style["scale"],
                show_attr_labels=style["show_attr_labels"],
                show_topic_labels=style["show_topic_labels"],
                edge_on=style["borders"],
                cbar_orientation=style["cbar_orientation"],
                font_prop=style["font_prop"],
                theme=style["theme"]
            )

    except KeyboardInterrupt:
        print("\n⛔ Interrupted by user.")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        print("Tip: Check that numbers are within range and names aren’t empty.")

if __name__ == "__main__":
    main()







