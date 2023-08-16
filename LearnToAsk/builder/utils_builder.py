import copy
import matplotlib.pyplot as plt
import re

from builder.decoding import is_feasible_action, update_action_history, \
    update_built_config
from builder.diff import dict_to_tuple, diff, get_diff
from utils import action_label2action_repr
from utils import BuilderActionExample


stop_action_label: int = 7 * 11 * 9 * 11


def is_an_id(string: str) -> bool:
    """
    Places a string in a context, then tests if it matches the ID format.

    Args:
        string (str): to be tested

    Returns:
        bool: True if an ID, False otherwise
    """
    line: AnyStr = re.sub(r'\d+', '', string)
    if line == 'B-A-C-': return True
    return False


def split_line(line: str) -> tuple:
    """
    Splits the input line, then returns the utterance, label, and corrected
    utterance depending on the number of elements in the line. 

    Args:
        line (str): to be split and return

    Returns:
        tuple: either consisting of three strings, two strings and None, or
               three None values
    """
    line_elems: list = line.split('\t')
    
    if len(line_elems) == 2:
        utterance: str = line_elems[0]
        label: str = line_elems[1]
        corrected_utterance: str| None = None
        
        return utterance, label, corrected_utterance
    
    elif len(line_elems) == 3:
        utterance: str = line_elems[0]
        label: str = line_elems[1]
        corrected_utterance: str| None = line_elems[2]
        
        return utterance, label, corrected_utterance
    
    else:
        print(f'Error {line}')
        
        return None, None, None


def compute_action_prf(fn: int, fp: int, tp: int) -> tuple:
    """
    Given false negative, false positive, and true positive counts, computes
    action precision, recall, and F1 values.

    Args:
        fn (int): count of false negatives
        fp (int): count of false positives
        tp (int): count of true positives

    Returns:
        tuple: precision, recall, and F1 values as floats
    """
    action_precision: float = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    action_recall: float = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    action_f1: float = (((2 * action_precision * action_recall) / 
                         (action_precision + action_recall)) 
                        if (action_precision + action_recall) > 0 else 0.0)
    
    return action_precision, action_recall, action_f1


def compute_metrics(raw_input: object, action_seq: list) -> tuple:
    """
    Computes the counts of false negatives, false positives, and true 
    positives given the raw input and action sequence.

    Args:
        raw_input (object)
        action_seq (list)

    Returns:
        tuple: false negatives, false positives, and true positives
    """
    initial_built_config: list = raw_input.initial_prev_config_raw
    ground_truth_end_built_config: list = raw_input.end_built_config_raw
    
    built_config_post_last_action = initial_built_config
    for action_label in action_seq:
        built_config_post_last_action = update_built_config(
            built_config_post_last_action, action_label
        )

    generated_end_built_config = built_config_post_last_action

    net_change_generated = diff(
        gold_config=generated_end_built_config, 
        built_config=initial_built_config
    )
    net_change_gt = diff(
        gold_config=ground_truth_end_built_config, 
        built_config=initial_built_config
    )

    net_change_generated: list = diff2actions(net_change_generated)
    net_change_gt: list = diff2actions(net_change_gt)

    fn, fp, tp = get_pos_neg_count(net_change_generated, net_change_gt)

    return fn, fp, tp


def evaluate_metrics(valid_pred_seqs: list, valid_raw_inputs: list) -> tuple:
    """
    Evaluates valid prediction sequences given raw inputs, returning precision,
    recall, and F1 scores.

    Args:
        valid_pred_seqs (list)
        valid_raw_inputs (list)

    Returns:
        tuple: contains precision, recall, F1 scores
    """
    total_val_fn: int = 0
    total_val_fp: int = 0
    total_val_tp: int = 0

    assert len(valid_pred_seqs) == len(valid_raw_inputs)

    for val_raw, val_pred_seq in zip(valid_raw_inputs, valid_pred_seqs):
        val_sscalar_label_seq: list = list(
            map(convert_to_scalar_label, val_pred_seq)
        )
        val_fn, val_fp, val_tp = compute_metrics(
            val_raw, val_sscalar_label_seq
        )
        total_val_fn += val_fn
        total_val_fp += val_fp
        total_val_tp += val_tp

    val_action_precision, val_action_recall, val_action_f1 = compute_action_prf(
        total_val_fn, total_val_fp, total_val_tp
    )

    return val_action_precision, val_action_recall, val_action_f1


def display_evaluation(train: dict, val: dict) -> None:
    """
    Displays the evaluation of the training performance at each epoch.

    Args:
        train (dict)
        val (dict)
    """
    train_loss: list = train["loss"]
    train_accuracy: list = train["accuracy"]
    val_loss: list = val["loss"]
    val_accuracy: list = val["accuracy"]

    train_loss_labels: list = ["Train Loss per Epoch", "Loss", "Epoch"]
    train_accuracy_labels: list = ["Overall Train Accuracy per Epoch", 
                                   "Accuracy", "Epoch"]
    val_loss_labels: list = ["Validation Loss per Epoch", "Loss", "Epoch"]
    val_accuracy_labels: list = ["Overall Validation Accuracy per Epoch", 
                                 "Accuracy", "Epoch"]                               

    train_loss_axes: list = [1, len(train_loss), 
                             min(train_loss), max(train_loss)]
    train_accuracy_axes: list = [1, len(train_accuracy), 
                                 min(train_accuracy), max(train_accuracy)]
    val_loss_axes: list = [1, len(val_loss), 
                           min(val_loss), max(val_loss)]
    val_accuracy_axes: list = [1, len(val_accuracy), 
                               min(val_accuracy), max(val_accuracy)]
    
    def plot_subplots(data: list, labels: list, axes: list, config: int) -> None:
        """
        Creates a subplot using the input data and configuration.

        Args:
            data (list): 1-D array containing data points
            labels (list): subplot title, x-axis title, y-axis title
            axes (list): x-min, x-max, y-min, y-max
            config (int): represents position in overall figure
        """
        plt.subplot(config)
        plt.plot(data)
        plt.title(labels[0])
        plt.xlabel(labels[1])
        plt.ylabel(labels[2])
        plt.axis(axes)

    plt.figure()
    plot_subplots(train_accuracy, train_accuracy_labels, train_accuracy_axes, 221)
    plot_subplots(train_loss, train_loss_labels, train_loss_axes, 222)
    plot_subplots(val_accuracy, val_accuracy_labels, val_accuracy_axes, 221)
    plot_subplots(val_loss, val_loss_labels, val_loss_axes, 222)
    plt.show()


def diff2actions(diff: dict) -> list:
    """
    Finds the actions necessary to take a built config to a gold config.

    Args:
        diff (dict)

    Returns:
        list
    """
    placements = diff["gold_minus_built"]
    placements = list(map(
        lambda block: add_action_type(block, "placement"),
        placements
    ))

    removals = diff["built_minus_gold"]
    # TODO: color None?
    removals = list(map(
        lambda block: add_action_type(block, "removal"),
        removals
    ))

    return placements + removals


def add_action_type(action: dict, placement_or_removal: str) -> dict:
    """
    Given a block and an action, makes a deep copy of the block dict, modifies
    the action_type with the input action, then returns the deep copy.

    Args:
        action (dict): block
        placement_or_removal (str): new action

    Returns:
        dict: updated block
    """
    assert placement_or_removal in ["placement", "removal"]

    action_copy: dict = copy.deepcopy(action)
    action_copy["action_type"] = placement_or_removal

    return action_copy


def get_pos_neg_count(generated_actions: list, gt_actions: list) -> tuple:
    """
    Finds the counts of false negatives, false positives, and true positives.

    Args:
        generated_actions (list)
        gt_actions (list)

    Returns:
        tuple: false negatives, false positives, and true positives
    """
    net_change_generated = set(map(dict_to_tuple, generated_actions))
    net_change_gt = set(map(dict_to_tuple, gt_actions))

    fn = len(net_change_gt - net_change_generated)
    fp = len(net_change_generated - net_change_gt)
    tp = len(net_change_generated & net_change_gt)

    return fn, fp, tp


def get_feasibile_location(built_config: list) -> list:
    """
    Generates a list with 1089 locations, 1 means being feasible.

    Args:
        built_config (list)

    Returns:
        list
    """
    location_mask: list = []

    for action_label in range(0, 7 * 11 * 9 * 11, 7):
        is_feasible: int = 0

        # Test placement and removal, respectively
        for action_id in [0, 6]:
            action_label_test: int = action_label + action_id

            if is_feasible_action(built_config, action_label_test):
                is_feasible = 1
                break

        location_mask.append(is_feasible)
    
    return location_mask


def convert_to_scalar_label(pred: tuple) -> int:
    """
    Converts the prediction, given as a tuple, to a scalar label.

    Args:
        pred (tuple)

    Returns:
        int
    """
    location_pred, action_type_pred, color_pred = pred
    
    if action_type_pred == 2:
        return int(stop_action_label)
        
    elif action_type_pred == 1:
        return int(location_pred * 7 + 6)

    else:
        return int(location_pred * 7 + color_pred)


# bounds of the build region
x_min: int = -5
x_max: int = 5
y_min: int = 1
y_max: int = 9
z_min: int = -5
z_max: int = 5 
location2xyz: dict = {}
location_id: int = 0

for x in range(x_min, x_max + 1):
    for y in range(y_min, y_max + 1):
        for z in range(z_min, z_max + 1):
            location2xyz[location_id] = (x, y, z)
            location_id += 1
