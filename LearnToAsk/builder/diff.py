import numpy as np
import random
import sys

from scipy.spatial import distance

# NOTE: THIS CODE NEEDS TO BE MAINTAINED FOR BOTH PYTHON 2 AND 3 COMPATIBILITY

build_region_specs: dict = {
    "x_min_build": -5,
    "x_max_build": 5,
    "y_min_build": 1,
    "y_max_build": 9,
    "z_min_build": -5,
    "z_max_build": 5
}

all_possible_rot_values: int = [0, 90, 180, -90, -180]

rot_matrices_dict: dict = {}
for rot_value in all_possible_rot_values:
    theta_yaw = np.radians(-1 * rot_value)
    c, s = np.cos(theta_yaw), np.sin(theta_yaw)
    R_yaw = np.matrix([ [ c, 0, -s ], [ 0, 1, 0 ], [ s, 0, c ] ])
    rot_matrices_dict[rot_value] = R_yaw


def is_feasible_next_placement(
    block: dict, built_config: list, extra_check: bool
) -> bool:
    """
    Does various checks on the input block given the built config and returns
    a boolean value indicating if it is feasible for the next placement.

    Args:
        block (dict)
        built_config (list)
        extra_check (bool)

    Returns
        bool: feasible or not
    """
    # checks if there is an existing block at block's location
    if extra_check and conflicting_block_exists(block, built_config):
        return False

    # checks if block is on ground
    if block_on_ground(block):
        return True

    # checks if block has a supporting block
    if block_with_support(block, built_config):
        return True

    else:
        return False


def conflicting_block_exists(block: dict, built_config: list) -> bool:
    """
    Determines if there is a conflicting block given a block and the built
    config.

    Args:
        block (list)
        built_config (list)

    Returns:
        bool: True if there is a conflict, False otherwise
    """
    for existing_block in built_config:
        if conflicts(existing_block, block):
            return True

    return False


def conflicts(existing_block: dict, block: dict) -> bool:
    """
    Determines if there is a conflict between two blocks.

    Args:
        existing_block (dict): contains block's coordinates
        block (dict): contains block's coordinates

    Returns:    
        bool: True if there is a conflict, False otherwise
    """
    return (existing_block["x"] == block["x"] and 
            existing_block["y"] == block["y"] and 
            existing_block["z"] == block["z"])


def block_on_ground(block: dict) -> bool:
    """
    Determines if the block is on the ground.

    Args:
        block (dict): contains block's coordinates

    Returns:
        bool: True if on the ground, False otherwise
    """
    return block["y"] == 1


def block_with_support(block: dict, built_config: list) -> bool:
    """
    Determines if the input block has supports along the x, y, or Z axes.

    Args:
        block (dict): contains block's coordinates
        built_config (list): contains existing blocks' coordinates

    Returns:
        bool: True if supported, False otherwise
    """
    for existing_block in built_config:
        if supports(existing_block, block):
            return True

    return False


def supports(existing_block: dict, block: dict) -> bool:
    """
    Given a block and an existing block, determines if the existing block
    supports the input block along one of its axes.

    Args:
        existing_block (dict): contains block's coordinates
        block (dict): contains block's coordinates

    Returns:    
        bool: True if it supports the block, False otherwise
    """
    x_support: bool = (abs(existing_block["x"] - block["x"]) == 1 and 
                       existing_block["y"] == block["y"] and 
                       existing_block["z"] == block["z"])
    y_support: bool = (abs(existing_block["y"] - block["y"]) == 1 and 
                       existing_block["x"] == block["x"] and 
                       existing_block["z"] == block["z"])
    z_support: bool = (abs(existing_block["z"] - block["z"]) == 1 and 
                       existing_block["x"] == block["x"] and 
                       existing_block["y"] == block["y"])

    return x_support or y_support or z_support


def get_diff(
    gold_config: list[dict], 
    built_config: list[dict], 
    optimal_alignment: list | None = None
) -> tuple[dict, list]:
    """
    Given the gold config, built condif, and optional optimal alignment,
    returns the minimal difference in built config space that would take the
    built config to the gold config. This includes the following information:
    the original built config, a perturbed config, and the transformation to
    transform the former into the latter.
    
    Args:
        gold_config (list[dict])
        built_config (list[dict])
        optimal alignment (list | None)

    Returns:
        tuple[dict, list]
    """
    # generates all possible perturbations of built config in the build region
    perturbations: list = generate_perturbations(
        built_config, gold_config=gold_config, 
        optimal_alignment=optimal_alignment
    )

    # computes diffs for each perturbation
    diffs: list = list(
        [
            diff(
                gold_config = gold_config, built_config = t.perturbed_config
            ) for t in perturbations
        ]
    )

    # converts diffs back to actions in the built config space and not the 
    # perturbed config space; filter out perturbations that yield infeasible 
    # diff actions (those outside the build region)
    perturbations_and_diffs: list = list(
        [
            x for x in list(
                zip(perturbations, diffs)) 
                if is_feasible_perturbation(x[0], x[1]
            )
        ]
    )

    # recomputes diffs in gold config space
    perturbations_and_diffs: list = list(
        [
            (
                x[0], Diff(
                    diff_built_config_space=x[1], 
                    diff_gold_config_space=None
                )
            ) for x in perturbations_and_diffs
        ]
    )

    # selects perturbation with min diff
    min_perturbation_and_diff: list = min(
        perturbations_and_diffs, 
        key=lambda t: (
            len(t[1].diff_built_config_space["gold_minus_built"]) + 
            len(t[1].diff_built_config_space["built_minus_gold"])
        )
    )

    # gets all minimal diffs
    diff_sizes: list = list(
        [
            (len(t[1].diff_built_config_space["gold_minus_built"]) + 
            len(t[1].diff_built_config_space["built_minus_gold"]) 
            for t in perturbations_and_diffs)
        ]
    )
    min_diff_size: int = min(diff_sizes)

    perturbations_and_diffs_and_diff_sizes: list = list(
        zip(perturbations_and_diffs, diff_sizes)
    )
    perturbations_and_minimal_diffs_and_diff_sizes: list = list(
        [
            x for x in perturbations_and_diffs_and_diff_sizes 
            if x[1] == min_diff_size
        ]
    )

    # reformats final output
    perturbations_and_minimal_diffs: list = list(
        [
            PerturbedConfigAndDiff(
                perturbed_config=x[0][0], diff=x[0][1]
            ) for x in perturbations_and_minimal_diffs_and_diff_sizes
        ]
    )

    return (min_perturbation_and_diff[1].diff_built_config_space, 
            perturbations_and_minimal_diffs)


def is_feasible_perturbation(
    perturbed_config: PerturbedConfig, diff: dict
) -> bool:
    """
    Determines if the perturbation is feasible.
    
    Args:
        perturbed_config (PerturbedConfig)
        diff (dict)

    Returns:
        bool: True if feasible, False otherwise
    """
    # NOTE: This function mutates "diff". DO NOT CHANGE THIS BEHAVIOR!
    
    def find_orig_block(block: dict, block_pairs: list[tuple]) -> list:
        """
        Given a block and a block pair list, returns the original block if it
        matches with the input block by using a generator.

        Args:
            block (dict)
            block_pairs (list[tuple])

        Returns:
            list: config of original block
        """
        return next(x[1] for x in block_pairs if x[0] == block)

    for key, diff_config in list(diff.items()):
        # retrieves from the original built config instead of applying 
        # inverse transformation
        if key == "built_minus_gold":
            block_pairs: list = list(
                zip(
                    perturbed_config.perturbed_config, 
                    perturbed_config.original_config
                )
            )
            diff[key] = list(
                [find_orig_block(x, block_pairs) for x in diff_config]
            )
        else:
            diff[key] = invert_perturbation_transform(
                config=diff_config,
                perturbed_config=perturbed_config
            )

    return is_feasible_config(diff["gold_minus_built"])


def is_feasible_config(config: list) -> bool:
    """
    Determines if the config is feasible by determining if each block in its
    makeup is feasible.

    Args:
        config (list): contains blocks as dicts of coordinates

    Returns:
        bool: True if feasible, False otherwise
    """
    def is_feasible_block(d: dict) -> bool:
        """
        Determines if a block is feasible by considering its coordinates.

        Args:
            d (dict): contains block's coordinates

        Returns:
            bool: True if feasible, False otherwise
        """
        return ((build_region_specs["x_min_build"] <= d["x"] <= 
                 build_region_specs["x_max_build"]) and 
                (build_region_specs["y_min_build"] <= d["y"] <= 
                 build_region_specs["y_max_build"]) and 
                (build_region_specs["z_min_build"] <= d["z"] <= 
                 build_region_specs["z_max_build"]))

    return all(is_feasible_block(block) for block in config)


def diff(gold_config: list, built_config: list) -> dict:
    """
    Shows the difference between the gold and built configs.

    Args:
        gold_config (list)
        built_config (list)

    Returns:
        dict
    """
    gold_config_reformatted: list = list(map(dict_to_tuple, gold_config))
    built_config_reformatted: list = list(map(dict_to_tuple, built_config))

    gold_minus_built: set = (
        set(gold_config_reformatted) - set(built_config_reformatted)
    )
    built_minus_gold: set = (
        set(built_config_reformatted) - set(gold_config_reformatted)
    )

    gold_minus_built: list = list(map(dict, gold_minus_built))
    built_minus_gold: list = list(map(dict, built_minus_gold))

    return {
        "gold_minus_built": gold_minus_built,
        "built_minus_gold": built_minus_gold
    }


def dict_to_tuple(d: dict) -> tuple:
    """
    Converts a dict to a tuple.

    Args:
        d (dict)

    Returns:
        tuple
    """
    return tuple(sorted(d.items()))


def generate_perturbations(
    config: list, 
    gold_config: list, 
    optimal_alignment: list | None = None
) -> list[PerturbedConfig]:
    """
    Given the target built config, the gold config, and an optional list of
    optimal alignments, it generates a list of PerturbedConfig objects.
    
    Args:
        config (list)
        gold_config (list)
        optimal_alignment (list | None)

    Returns:
        list[PerturbedConfig]: all perturbations of the config in build region
    """

    if optimal_alignment != None:
        perturbation: PerturbedConfig = generate_perturbation(
            config, 
            x_target=optimal_alignment[0], 
            z_target=optimal_alignment[1], 
            rot_target=optimal_alignment[2], 
            gold_config=gold_config
        )

        return [perturbation]

    all_x_values: list = [
        i for i in range(
            build_region_specs["x_min_build"] - 5, 
            build_region_specs["x_max_build"] + 1 + 5
        )
    ]
    all_z_values: list = [
        i for i in range(
            build_region_specs["z_min_build"] - 5, 
            build_region_specs["z_max_build"] + 1 + 5
        )
    ]
    all_rot_values: list = [0, 90, 180, -90]

    perturbations: list = []

    for x in all_x_values:
        for z in all_z_values:
            for rot in all_rot_values:
                perturbation: PerturbedConfig = generate_perturbation(
                    config, 
                    x_target=x, 
                    z_target=z, 
                    rot_target=rot, 
                    gold_config=gold_config
                )
                perturbations.append(perturbation)

    return perturbations


def perturb_builder_position(
    dummy_block: dict, 
    x_target: int, 
    z_target: int, 
    rot_target: int
) -> dict:
    """
    Translates and rotates the dummy block according to specified inputs.

    Args:
        dummy_block (dict)
        x_target (int)
        z_target (int)
        rot_target (int)

    Returns:
        dict: perturbed dummy block
    """
    # moves origin to x, z and with rotation; computes diff
    x_source: int = 0
    z_source: int = 0
    x_diff: int = x_target - x_source
    z_diff: int = z_target - z_source

    # translates
    def f(d: dict, x_diff: int, z_diff: int) -> dict:
        """
        Translates the input block according to the x and z diff values.

        Args:
            d (dict): block to be translated
            x_diff (int): difference to be applied to the x axis
            z_diff (int): difference to be applied to the z axis

        Returns:
            dict: translated block coordinates
        """
        return {
            'x': d["x"] - x_diff,
            'y': d["y"],
            'z': d["z"] - z_diff,
            'type': d["type"]
        }

    dummy_block_translated: dict = f(dummy_block, x_diff=x_diff, z_diff=z_diff)

    # rotates; rotates about origin; obtains yaw rotation matrix
    R_yaw: np.matrix = rot_matrices_dict[-1 * rot_target]

    def h(d: dict, rot_matrix: np.matrix) -> dict:
        """
        Rotates the input block given the rotation matrix.

        Args:
            d (dict): block to be rotated
            rot_matrix (np.matrix): rotations to be applied

        Returns:
            dict: rotated block coordinates
        """
        v = np.matrix([ [ d["x"] ], [ d["y"] ], [ d["z"] ] ])
        v_new = rot_matrix * v

        return {
            'x': v_new.item(0),
            'y': v_new.item(1),
            'z': v_new.item(2),
            'type': d["type"]
        }

    return h(dummy_block_translated, rot_matrix=R_yaw)


def generate_perturbation(
    config: list, 
    x_target: int, 
    z_target: int, 
    rot_target: int, 
    gold_config: list
) -> PerturbedConfig:
    """
    Generates a PerturbedConfig based on the inputs, performing changes to the
    input config.

    Args:
        config (list)
        x_target (int)
        z_target (int)
        rot_target (int)
        gold_config (list)

    Returns:    
        PerturbedConfig
    """
    if not config:
        # computes diff
        x_source: int = 0
        z_source: int = 0
        x_diff: int = x_target - x_source
        z_diff: int = z_target - z_source

        return PerturbedConfig(
            perturbed_config=[],
            x_target=x_target,
            z_target=z_target,
            rot_target=rot_target,
            rot_axis_pivot=(0, 0, 0),
            translation=(x_diff, z_diff),
            original_config=config
        )

    # moves origin to x, z and with rotation
    # computes diff
    x_source: int = 0
    z_source: int = 0
    x_diff: int = x_target - x_source
    z_diff: int = z_target - z_source

    # translates
    def f(d: dict, x_diff: int, z_diff: int) -> dict:
        """
        Translates the input block according to the x and z diff inputs.

        Args:
            d (dict): block to be translated
            x_diff (int): difference to be applied to the x axis
            z_diff (int): difference to be applied to the z axis

        Returns:    
            dict: translated block
        """
        return {
            'x': d["x"] - x_diff,
            'y': d["y"],
            'z': d["z"] - z_diff,
            'type': d["type"]
        }

    config_translated: list = list(
        [f(t, x_diff = x_diff, z_diff = z_diff) for t in config]
    )

    # rotates; rotates about origin; obtain yaw rotation matrix
    R_yaw: np.matrix = rot_matrices_dict[-1 * rot_target]

    def h(d: dict, rot_matrix: np.matrix) -> dict:
        """
        Rotates input block according to specifications in rotation matrix.

        Args:
            d (dict): block to be rotated
            rot_matrix (np.matrix): rotation to be applied

        Returns:
            dict: rotated block coordinates
        """
        v: np.matrix = np.matrix([ [ d["x"] ], [ d["y"] ], [ d["z"] ] ])
        v_new: np.matrix = rot_matrix * v

        return {
            'x': int(round(v_new.item(0))),
            'y': int(round(v_new.item(1))),
            'z': int(round(v_new.item(2))),
            'type': d["type"]
        }

    config_translated_rotated: list = list(
        [h(t, rot_matrix = R_yaw) for t in config_translated]
    )

    return PerturbedConfig(
        perturbed_config=config_translated_rotated,
        x_target=x_target,
        z_target=z_target,
        rot_target=rot_target,
        rot_axis_pivot=(0, 0, 0),
        translation=(x_diff, z_diff),
        original_config=config
    )


def invert_perturbation_transform(
    config: dict, 
    perturbed_config: PerturbedConfig
) -> list:
    """
    Inverts both the rotation and perturbation as specified in the 
    PerturbedConfig.

    Args:
        config (dict)
        perturbed_config (PerturbedConfig)

    Returns:
        list
    """
    # rotates
    rot_target: int = -1 * perturbed_config.rot_target

    # rotates about pivot
    # obtains yaw rotation matrix
    R_yaw: np.matrix = rot_matrices_dict[-1 * rot_target]

    def h(d: dict, rot_matrix: np.matrix) -> dict:
        """
        Rotates the input block according to the rotation matrix.

        Args:
            d (dict)
            rot_matrix (np.matrix)

        Returns:
            dict
        """
        v: np.matrix = np.matrix([[ d["x"]], [d["y"]], [d["z"]]])
        v_new: np.matrix = rot_matrix * v

        return {
            'x': int(round(v_new.item(0))),
            'y': int(round(v_new.item(1))),
            'z': int(round(v_new.item(2))),
            'type': d["type"]
        }

    config_rotated: list = list([h(t, rot_matrix = R_yaw) for t in config])

    x_diff: int = -1 * perturbed_config.translation[0]
    z_diff: int = -1 * perturbed_config.translation[1]

    # translate
    def f(d: dict, x_diff: int, z_diff: int) -> dict:
        """
        Translates the input block according to specified x and z diff values.

        Args:
            d (dict)
            x_diff (int)
            z_diff (int)

        Returns:
            dict
        """
        return {
            'x': d["x"] - x_diff,
            'y': d["y"],
            'z': d["z"] - z_diff,
            'type': d["type"]
        }

    return list(
        [f(t, x_diff = x_diff, z_diff = z_diff) for t in config_rotated]
    )


class PerturbedConfig:
    def __init__(
        self, 
        perturbed_config: list, 
        x_target: int, 
        z_target: int, 
        rot_target: int, 
        rot_axis_pivot: tuple, 
        translation: tuple, 
        original_config: list
    ):
        self.perturbed_config: list = perturbed_config
        self.rot_target: int = rot_target
        self.rot_axis_pivot: tuple = rot_axis_pivot
        self.translation: tuple = translation
        self.original_config: list = original_config
        self.x_target: int = x_target
        self.z_target: int = z_target


class Diff:
    def __init__(
        self, 
        diff_built_config_space: dict, 
        diff_gold_config_space: None
    ):
        self.diff_built_config_space: dict = diff_built_config_space
        self.diff_gold_config_space: None = diff_gold_config_space


class PerturbedConfigAndDiff:
    def __init__(self, perturbed_config: list, diff: list):
        self.perturbed_config: list = perturbed_config
        self.diff: list = diff
