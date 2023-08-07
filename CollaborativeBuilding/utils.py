import argparse
import copy
import csv
import git
import json
import nltk
import numpy as np
import os
import pickle
import random
import re
import sys
import torch
import xml.etree.ElementTree as ET

from datetime import datetime
from glob import glob
from os.path import join, isdir
from sklearn.model_selection import train_test_split as tt_split
from torch.autograd import Variable


class BuilderActionExample():
	def __init__(
		self, 
		action: BuilderAction | None, 
		built_config: list[dict] | None, 
		prev_config: list[dict] | None, 
		action_history: list[BuilderAction] | None
	):
		self.action: BuilderAction | None = action
		self.built_config: list[dict] | None = built_config
		self.prev_config: list[dict] | None = prev_config
		self.action_history: list[BuilderAction] | None = action_history

	def is_action(self) -> bool:
		"""
		Determines if the action is a BuilderAction.

		Returns:
			bool: true if BuilderAction, false if not
		"""
		return isinstance(self.action, BuilderAction)

	def is_stop_token(self) -> bool:
		"""
		Determines if the action is a stop token.

		Returns:
			bool: true if None, false otherwise
		"""
		return self.action == None

	def __eq__(self, other: Any) -> NotImplemented | bool:
		"""
		Compares the object against another object.

		Args:
			other (Any): object being compared to this one

		Returns:
			NotImplemented | bool: returns NotImplemented if the other object
								   is not an instance of BuilderActionExample,
								   bool otherwise (whose value is determined
								   by comparing several attributes)
		"""
		if not isinstance(other, BuilderActionExample):
			# don't attempt to compare against unrelated types
			return NotImplemented

		return self.action == other.action and \
			self.built_config == other.built_config and \
				self.prev_config == other.prev_config and \
					self.action_history == other.action_history


class BuilderAction():
    """ Class representing a builder's action. """
    def __init__(
		self, 
		block_x: int, 
		block_y: int, 
		block_z: int, 
		block_type: str,
        action_type: str, 
		weight: int | None = None
	):
        """
        Args:
            block_x (int): x-coordinate of block involved in action
            block_y (int): y-coordinate of block involved in action
            block_z (int) z-coordinate of block involved in action
            block_type (string): block type (i.e., color)
            action_type (string): either "pickup" or "putdown"
        """
        assert action_type in ["putdown", "pickup"]

        self.action_type: str = ("placement" 
								 if action_type == "putdown" 
								 else "removal")  # Is this correct?
        self.block: dict = {
            "x": block_x,
            "y": block_y,
            "z": block_z,
            "type": block_type
        }
        self.weight: int | None = weight

    def print(self) -> None:
		"""
		When the object is printed, prints the values of all attributes.
		"""
		print(f"action type: {str(self.action_type)}")
		print(f"x: {str(self.block['x'])}")
		print(f"y: {str(self.block['y'])}")
		print(f"z: {str(self.block['z'])}")
		print(f"type: {str(self.block['type'])}")
		print(f"weight: {str(self.weight)}")

    def __eq__(self, other: Any) -> NotImplemented | bool:
		"""
		Compares the object against another object.

		Args:
			other (Any): object being compared to this one

		Returns:
			NotImplemented | bool: returns NotImplemented if the other object
								   is not an instance of BuilderActionExample,
								   bool otherwise (whose value is determined
								   by comparing several attributes)
		"""
        if not isinstance(other, BuilderAction):
            # don't attempt to compare against unrelated types
            return NotImplemented

        return self.action_type == other.action_type and \
			self.block == other.block and \
				self.weight == other.weight

# TODO: Obtain from other repo
color_regex: Pattern = re.compile("red|orange|purple|blue|green|yellow")

# assigning IDs to block types aka colors
type2id: dict = {
	"orange": 0,
	"red": 1,
	"green": 2,
	"blue": 3,
	"purple": 4,
	"yellow": 5
}

id2type: dict = {v: k for k, v in type2id.items()}

# assigning IDs to block placement/removal actions
action2id: dict = {
	"placement": 0,
	"removal": 1
}

# bounds of the build region
x_min: int = -5
x_max: int = 5
y_min: int = 1
y_max: int = 9
z_min: int = -5
z_max: int = 5 # TODO: Obtain from other repo
x_range: int = x_max - x_min + 1
y_range: int = y_max - y_min + 1
z_range: int = z_max - z_min + 1

# map from label to detailed info about label
label2details: dict = {}
label_index: int = 0

for x in range(x_min, x_max + 1):
	for y in range(y_min, y_max + 1):
		for z in range(z_min, z_max + 1):
			for cell_action_label in range(7): # 7623 times -- 0 through 7622
				label2details[label_index] = (x, y, z, cell_action_label)
				label_index += 1

details2struct_dict: dict = {}
for details in label2details.values():
	struct: BuilderActionExample = BuilderActionExample( # TODO: can this be simplified by using BuilderAction instead?
		action=BuilderAction(
			block_x=details[0], block_y=details[1], block_z=details[2],
			block_type=id2type[details[3]] if details[3] < 6 else None,
			action_type="putdown" if details[3] < 6 else "pickup",
			weight=None
		),
		built_config=None,
		prev_config=None,
		action_history=None
	)
	details2struct_dict[details] = struct

stop_action_label: int = 7 * 11 * 9 * 11
stop_action_label_tensor: torch.Tensor = torch.tensor(stop_action_label)

if torch.cuda.is_available():
	stop_action_label_tensor = stop_action_label_tensor.cuda()

stop_action_details: None = None
stop_action_struct: BuilderActionExample = BuilderActionExample(
	action=None,
	built_config=None,
	prev_config=None,
	action_history=None
)


def details2struct(details: str | None) -> BuilderActionExample:
	"""
	Given a string, rerturns a BuilderActionExample object from the global
	details2struct_dict dictionary. If the input is None, returns the global
	BuilderActionExample object, stop_action_struct.

	Args:
		details (str | None)

	Returns:
		BuilderActionExample
	"""
	if details != None:
		return details2struct_dict[details]
	
	else: # stop action
		return stop_action_struct


# get repr for decoder input # TODO: dict needed -- like embedding matrix?
def f2(builder_action: BuilderActionExample) -> torch.Tensor:
	"""
	Description

	Args:
		builder_action (BuilderActionExample)

	Returns:
		torch.Tensor
	"""
    if builder_action.action == None: # start action # TODO: organize cases better
        return torch.Tensor([0] * 11)

    action_type: str = builder_action.action.action_type
    action_id: int = action2id[action_type]
    action_type_one_hot_vec: list = [0] * len(action2id)
    action_type_one_hot_vec[action_id] = 1

    color_one_hot_vec: list = [0] * len(type2id)
    if action_type == "placement":
        color: str = builder_action.action.block["type"]
        color_id: int = type2id[color]
        color_one_hot_vec[color_id] = 1

    x: str = builder_action.action.block["x"]
    y: str = builder_action.action.block["y"]
    z: str = builder_action.action.block["z"]
    location_vec: list = [x, y, z]

    repr: list = action_type_one_hot_vec + color_one_hot_vec + location_vec

    return torch.Tensor(repr)


def action_label2action_repr(action_label: str) -> torch.Tensor:
	"""
	Args:
		action_label (str)

	Returns:
		torch.Tensor
	"""
	assert action_label != stop_action_label
	return f2(details2struct(label2details.get(action_label)))


def should_prune_seq(seq: set) -> bool:
	"""
	Determines if the sequence should be pruned, based on if it has the stop 
	action label.

	Args:
		seq (set)

	Returns:
		bool: true if it carries the stop action label, false otherwise
	"""
	return seq[-1] == stop_action_label


def prune_seq(seq: set, should_prune_seq: bool) -> int:
	"""
	Prunes the sequence, giving the last element of the set.

	Args:
		seq (set)
		should_prune_seq (bool)

	Returns:
		int: stop action label
	"""
	return seq[:-1] if should_prune_seq else seq


class Logger(object):
	"""
	Simple logger that writes messages to both console and disk.
	"""

	def __init__(self, logfile_path: str):
		"""
		Args:
			logfile_path (str): path to where the log file should be saved
		"""
		self.terminal: TextIO = sys.stdout
		self.log: TextIOWrapper = open(logfile_path, "a")

	def write(self, message: str) -> None:
		"""
		Writes a message to both stdout and logfile.

		Args:
			message (str)
		"""
		self.terminal.write(message)
		self.log.write(message)
		self.log.flush()

	def flush(self) -> None:
		"""
		Does nothing.
		"""
		pass


class EncoderContext:
	"""
	Output of an encoder set up for use in a corresponding decoder
		- decoder_hidden, decoder_input_concat, etc. point to various ways of 
		  conditioning the decoder on the encoder's output
		- Each is initialized appropriately with the the encoder's output so 
		  as to be used in the decoder
	"""
	def __init__(
		self, 
		decoder_hidden=None, 
		decoder_input_concat=None, 
		decoder_hidden_concat=None, 
		decoder_input_t0=None, 
		attn_vec=None
	):
		self.decoder_hidden = decoder_hidden
		self.decoder_input_concat = decoder_input_concat
		self.decoder_hidden_concat = decoder_hidden_concat
		self.decoder_input_t0 = decoder_input_t0
		self.attn_vec = attn_vec


def take_last_hidden(
	hidden, 
	num_hidden_layers: int, 
	bidirectional: int, 
	batch_size: int, 
	rnn_hidden_size: int
):
	"""
	Args:
		hidden: raw hidden returned from RNN
		num_hidden_layers (int)
		bidirectional (int)
		batch_size (int)
		rnn_hidden_size (int)

	Returns:
		reshape and take only last layer's hidden state
	"""
	# (num_layers, num_directions, batch, hidden_size)
	hidden = hidden.view(
		num_hidden_layers, bidirectional, batch_size, rnn_hidden_size
	)

	# hidden: (num_directions, batch, hidden_size)
	hidden = hidden[-1] 

	return hidden


def get_logfiles(data_path: str, split: str | None = None) -> list:
	"""
	Gets all CwC observation files along without the corresponding gold config. 
	According to a given split. Split can be "train", "test" or "val".

	Args:
		data_path (str): path to the CwC observation files
		split (str | None): specifies which split

	Returns:
		list: contains log files with gold configurations
	"""
	return get_logfiles_with_gold_config(
		data_path=data_path, gold_configs_dir=None, 
		split=split, with_gold_config=False
	)


def get_logfiles_with_gold_config(
	data_path: str, 
	gold_configs_dir: str, 
	split: str | None = None, 
	with_gold_config: bool = True, 
	from_aug_data: bool = False
) -> list:
	"""
	Gets all CwC observation files along with the corresponding gold config, 
	according to a given split. Split can be "train", "test" or "val".

	Args:
		data_path (str)
		gold_configs_dir (str)
		split (str | None)
		with_gold_config (bool)
		from_aug_data (bool)
	"""
	# gets required configs
	with open(f"{data_path}splits.json") as json_data:
		data_splits: dict[str, list] = json.load(json_data)

	configs_for_split: list[str] = data_splits[split]

	# gets all postprocessed observation files along with gold config data
	jsons: list = []

	all_data_root_dirs: Iterator = filter(
		lambda x: isdir(join(data_path, x)), os.listdir(data_path)
	)

	for data_root_dir in all_data_root_dirs:
		logs_root_dir: str = join(data_path, data_root_dir, "logs")

		all_log_dirs: Iterator = filter(
			lambda x: isdir(join(logs_root_dir, x)), os.listdir(logs_root_dir)
		)

		for log_dir in all_log_dirs:
			config_name: AnyStr = re.sub(
				r"B\d+-A\d+-|-\d\d\d\d\d\d\d+", "", log_dir
			)

			if config_name not in configs_for_split:
				continue

			if with_gold_config:
				config_xml_file: str = join(
					gold_configs_dir, config_name + ".xml"
				)
				config_structure: list[dict] = get_gold_config(config_xml_file)

			logfile: str = join(
				logs_root_dir, log_dir, "postprocessed-observations.json"
			)

			with open(logfile) as f:
				loaded_json: dict = json.loads(f.read())
				loaded_json["from_aug_data"] = from_aug_data

				if with_gold_config:
					loaded_json["gold_config_name"] = config_name
					loaded_json["gold_config_structure"] = config_structure
					loaded_json["log_dir"] = log_dir
					loaded_json["logfile_path"] = logfile

				jsons.append(loaded_json)

	return jsons


# TODO: Obtain from other repo
def get_gold_config(gold_config_xml_file: str) -> list[dict]: 
	"""
	Given the path to the gold config file, loads and returns the contents as
	a list of dicts.

	Args:
		gold_config_xml_file (str): the XML file for a gold configuration

	Returns:
		list[dict]: the gold config as a list of dicts -- one dict per block
	"""
	with open(gold_config_xml_file) as f:
		all_lines = map(lambda t: t.strip(), f.readlines())

	gold_config_raw = map(ET.fromstring, all_lines)
	displacement = 100 # TODO: Obtain from other repo

	def reformat(block) -> dict:
		return {
			"x": int(block.attrib["x"]) - displacement,
			"y": int(block.attrib["y"]),
			"z": int(block.attrib["z"]) - displacement,
			"type": color_regex.findall(block.attrib["type"])[0]
		}

	gold_config: list[dict] = list(map(reformat, gold_config_raw))

	return gold_config


def get_built_config(observation: dict) -> list[dict]:
	"""
	Args:
		observation: the observations for a cetain world state

	Returns:
		list[dict]: the built config for that state
	"""
	built_config_raw: list = observation["BlocksInGrid"]
	built_config: list = list(map(reformat, built_config_raw))
	
	return built_config


def get_builder_position(observation: dict) -> dict[str, float]:
	"""
	From a given world state, returns the builder position.

	Args:
		observation (dict): one of the world states

	Returns:
		dict[str, float]: formatted builder position
	"""
	builder_position: dict = observation["BuilderPosition"]
	builder_position: dict = {
		"x": builder_position["X"],
		"y": builder_position["Y"],
		"z": builder_position["Z"],
		"yaw": builder_position["Yaw"],
		"pitch": builder_position["Pitch"]
	}

	return builder_position


def reformat(block: dict) -> dict[str, float]:
	"""
	Given a block, returns a formatted dict with its contents.

	Args:
		block (dict)

	Returns:
		dict[str, float]
	"""
	# NOTE: DO NOT CHANGE! Unicode to str conversion needed downstream when 
	# stringifying the dict.
	return {
		"x": block["AbsoluteCoordinates"]["X"],
		"y": block["AbsoluteCoordinates"]["Y"],
		"z": block["AbsoluteCoordinates"]["Z"],
		"type": color_regex.findall(str(block["Type"]))[0]
	}


def to_var(x, volatile: bool = False) -> Variable:
	"""
	Returns an input as a torch Variable, cuda-enabled if available.

	Args:
		x
		volatile (bool)

	Returns:
		Variable
	"""
	if torch.cuda.is_available():
		x = x.cuda()
	return Variable(x, volatile=volatile)


def timestamp() -> str:
	"""
	Simple timestamp marker for logging.
	
	Returns:	
		str: timestamp marker
	"""
	return f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"


def print_dir(path: str, n: int) -> str:
	"""
	Given a file path and an integer, returns a formatted string with the 
	path's directory. 

	Args:
		path (str): file pathway
		n (int): number of characters to be removed

	Returns:
		str: formatted string with path directory
	"""
	path: AnyStr = os.path.abspath(path).split("/")

	return "/".join(path[len(path) - n:])


def tokenize(utterance: str) -> tuple[list, set]:
	"""
	Tokenizes the input utterance and deals with several special cases.

	Args:
		utterance (str): raw, untokenized utterance

	Returns:	
		tuple[list, set]: list of strings with the tokenized utterance, and a
						  set of strings that shows all changes made
	"""
	tokens: list = utterance.split()
	fixed: str = ""

	modified_tokens: set = set()
	for token in tokens:
		original: str = token

		# fix *word
		if len(token) > 1 and token[0] == '*':
			token = f'* {token[1:]}'

		# fix word*
		elif len(token) > 1 and token[-1] == '*' and token[-2] != '*':
			token = f'{token[:-1]} *'

		# fix word..
		if len(token) > 2 and token[-3] != '.' and ''.join(token[-2:]) == '..':
			token = f'{token[:-2]} ..'

		# split axb(xc) to a x b (x c)
		if len(token) > 2:
			m: Optional[Match[AnyStr]] = re.match(
				"([\s\S]*\d+)x(\d+[\s\S]*)", token
			)
			while m:
				token = m.groups()[0]+' x '+m.groups()[1]
				m = re.match("([\s\S]*\d+)x(\d+[\s\S]*)", token)

		if original != token:
			modified_tokens.add(f'{original} -> {token}')

		fixed += f'{token} '

	return nltk.tokenize.word_tokenize(fixed.strip()), modified_tokens


def get_config_params(config_file: str) -> tuple[list, dict]:
	"""
	Gets the contents and paramaters of the input config file.

	Args:
		config_file (str): pathway to config file

	Returns:
		tuple[list, dict]: content and parameters
	"""
	with open(config_file, 'r') as f:
		config_content: AnyStr = f.read()

	config_params: dict = {}
	ignore_params: list = [
		'model_path', 'data_dir', 'log_step', 'epochs', 
		'stop_after_n', 'num_workers', 'seed', 'suppress_logs'
	]

	for line in config_content.split('\n'):
		if len(line.split()) != 2:
			continue

		(param, value) = line.split()

		if not any(ignore_param in param for ignore_param in ignore_params):
			config_params[param] = parse_value(value)

	return config_content, config_params


def parse_value(value: str) -> Any:
	"""
	Given a value, tries various tests to determine the best type to convert
	it into, then returns that converted value.

	Args:
		value (str)

	Returns:
		Any: either None, int, float, bool, or str
	"""
	if value == 'None':
		return None

	try:
		return int(value)

	except ValueError:
		try:
			return float(value)

		except ValueError:
			if value.lower() == 'true' or value.lower() == 'false':
				return str2bool(value)

			return value


def str2bool(v: str) -> bool:
	"""
	Converts a string to a bool.

	Args:
		v (str): string representation of a boolean value

	Returns:
		bool: converted version of the input value
	"""
	return v.lower() == "true"


def load_pkl_data(filename: str) -> Any:
	"""
	Loads then returns the contents of a pickle file given its file name.

	Args:
		filename (str): name of pickle file

	Returns:
		Any: contents of pickle file
	"""
	with open(filename, 'rb') as f:
		data = pickle.load(f)
		print(f"Loaded data from '{os.path.realpath(f.name)}'")

	return data


def save_pkl_data(filename: str, data: Any, protocol: int | None = 3) -> None:
	"""
	Saves data to a pickle file in a given location.

	Args:
		filename (str): destination for pickle file
		data (Any): data to be pickled
		protocol (int | None): optional value for dump function
	"""
	with open(filename, 'wb') as f:
		pickle.dump(data, f, protocol=protocol)
		print(f"Saved data to '{os.path.realpath(f.name)}'")


def get_perspective_coordinates(x, y, z, yaw, pitch):
	# construct vector
	v: matrix = np.matrix(f'{x}; {y}; {z}')

	# construct yaw rotation matrix
	theta_yaw = np.radians(-1 * yaw)
	c, s = np.cos(theta_yaw), np.sin(theta_yaw)
	R_yaw = np.matrix(f'{c} {0} {-s}; {0} {1} {0}; {s} {0} {c}')

	# multiply
	v_new = R_yaw * v

	# construct pitch rotation matrix
	theta_pitch = np.radians(pitch)
	c, s = np.cos(theta_pitch), np.sin(theta_pitch)
	R_pitch = np.matrix(f'{1} {0} {0}; {0} {c} {s}; {0} {-s} {c}')

	# multiply
	v_final = R_pitch * v_new
	x_final = v_final.item(0)
	y_final = v_final.item(1)
	z_final = v_final.item(2)

	return (x_final, y_final, z_final)


vf: np.vectorize = np.vectorize(get_perspective_coordinates)


def get_perspective_coord_repr(builder_position: dict) -> np.ndarray:
	"""
	Given coordinates and the builder position, returns the perspective 
	coordinates in the form of a numpy array.

	Args:
		builder_position (dict)

	Returns:
		np.ndarray
	"""
	bx: float = builder_position["x"]
	by: float = builder_position["y"]
	bz: float = builder_position["z"]
	yaw: float = builder_position["yaw"]
	pitch: float = builder_position["pitch"]

	perspective_coords: np.ndarray = np.zeros((3, x_range, y_range, z_range))

	for x in range(x_range):
		for y in range(y_range):
			for z in range(z_range):
				xm, ym, zm = x - bx, y - by, z - bz
				perspective_coords[0][x][y][z] = xm
				perspective_coords[1][x][y][z] = ym
				perspective_coords[2][x][y][z] = zm

	px, py, pz = vf(
		perspective_coords[0], perspective_coords[1], 
		perspective_coords[2], yaw, pitch
	)
	
	return np.stack([px, py, pz])


def add_action_type(action: dict, placement_or_removal: str) -> dict:
	"""
	Given an action dict, adds a desired action, then returns the dict.

	Args:
		action (dict)
		placement_or_removal (str)

	Returns:
		dict
	"""
	assert placement_or_removal in ["placement", "removal"]

	action_copy: dict = copy.deepcopy(action)
	action_copy["action_type"] = placement_or_removal

	return action_copy


architect_prefix: str = "<Architect> "
builder_prefix: str = "<Builder> "


def get_data_splits(args: argparse.Namespace) -> None:
	"""
	Writes a file containing the train-val-test splits at the config level.

	Args:
		args (argparse.Namespace)
	"""
	# utils
	# TODO: import from another repo
	warmup_configs_blacklist: list = ["C3", "C17", "C32", "C38"]

	# gets all gold configs
	gold_configs: list = []

	for gold_config_xml_file in glob(f'{args.gold_configs_dir}/*.xml'):
		gold_config: list = gold_config_xml_file.split("/")[-1][:-4]
		gold_configs.append(gold_config)

	# filters out warmup ones
	gold_configs: list = list(
		filter(lambda x: x not in warmup_configs_blacklist, gold_configs)
	)

	# split; default is 0.75:0.25
	train_test_split: list = tt_split(gold_configs, random_state=args.seed)

	train_configs = train_test_split[0]
	test_configs = train_test_split[1]

	train_val_split: list = tt_split(train_configs, random_state=args.seed)

	train_configs = train_val_split[0]
	val_configs = train_val_split[1]

	# writes split to file
	splits: dict = {
		"train": train_configs,
		"val": val_configs,
		"test": test_configs
	}

	with open(f"{args.data_path}/splits.json", "w") as file:
		json.dump(splits, file)


def get_augmented_data_splits(
	data_path: str, gold_configs_dir: str, splits_json_for_orig_data: str
):
	"""
	Given the pathways, saves the augmented data splits.

	Args:
		data_path (str)
		gold_configs_dir (str)
		splits_json_for_orig_data (str)
	"""
	def find_set(orig_gold_config: str, orig_data_splits: Any) -> str | None:
		"""
		Returns the label of the inplut split.

		Args:
			orig_gold_config (str)
			orig_data_splits (Any)

		Returns:
			str | None: split label name or None if no match
		"""
		if orig_gold_config in orig_data_splits["train"]:
			return "train"

		elif orig_gold_config in orig_data_splits["val"]:
			return "val"

		elif orig_gold_config in orig_data_splits["test"]:
			return "test"

		else:
			return None # warmup config

	# loads original data splits
	with open(splits_json_for_orig_data) as json_data:
            orig_data_splits = json.load(json_data)

	# get all gold configs in augmented data
	gold_configs: list = []

	for gold_config_xml_file in glob(gold_configs_dir + '/*.xml'):
		gold_config: str = gold_config_xml_file.split("/")[-1][:-4]
		gold_configs.append(gold_config)

	# split
	aug_data_splits: dict[str, list] = {
		"train": [],
		"val": [],
		"test": []
	}

	for gold_config in gold_configs:
		# find right set -- train/test/val
		corresponding_orig_gold_config: str = gold_config.split("_")[0]
		split_set: str | None = find_set(
			corresponding_orig_gold_config, orig_data_splits
		)
		
		# assign to a set iff it's not a warmup config
		if split_set:
			aug_data_splits[split_set].append(gold_config)

	with open(f"{data_path}/splits.json", "w") as f:
		json.dump(aug_data_splits, f)

	print("\nSaving git commit hashes ...\n")

	write_commit_hashes("..", data_path, filepath_modifier="_splits_json")


def is_feasible_next_removal(block: dict, built_config: list) -> bool:
	"""
	Given a block and built config, identifies if it is feasible for the next
	removal.

	Args:
		block (dict)
		built_config (list)
	"""
	block_exists: bool = any(
		existing_block["x"] == block["x"] and \
			existing_block["y"] == block["y"] and \
				existing_block["z"] == block["z"] \
					for existing_block in built_config
	)

	return block_exists


def initialize_rngs(seed: int, use_cuda: bool = False) -> None:
	"""
	Initializes the ranges given a seed and a bool determining whether the
	user will use cuda or not.

	Args:
		seed (int)
		use_cuda (bool)
	"""
    np.random.seed(seed) # cpu vars
    torch.manual_seed(seed) # cpu vars
    random.seed(seed) # Python
    
	if use_cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) # gpu vars
        # torch.backends.cudnn.deterministic = True  #needed
        # torch.backends.cudnn.benchmark = False


def get_commit_hashes(models_repo_path: str) -> str:
	"""
	Gets the commit hashes given a path to the model repository.

	Args:
		model_repo_path (str)

	Returns:
		str: model repository commit hash
	"""
	models_repo: git.Repo = git.Repo(models_repo_path)
	models_repo_commit_hash: str = models_repo.head.object.hexsha

	return models_repo_commit_hash


def write_commit_hashes(
	models_repo_path: str, 
	dir_to_write: str, 
	filepath_modifier: str = ""
) -> None:
	"""
	Writes the commit hashes.

	Args:
		models_repo_path (str)
		dir_to_write (str)
		filepath_modifier (str)
	"""
	models_repo_commit_hash: str = get_commit_hashes(models_repo_path)

	all_csv_content: list[dict] = [
		{
			"repo_type": "models_repo",
			"repo_path": os.path.abspath(models_repo_path),
			"commit_hash": models_repo_commit_hash
		}
	]

	keys: list = all_csv_content[0].keys()

	with open(
		os.path.join(dir_to_write, f"commit_hashes{filepath_modifier}.csv"), 'w'
	) as output_file:
		dict_writer: csv.DictWriter = csv.DictWriter(output_file, keys)
		dict_writer.writeheader()
		dict_writer.writerows(all_csv_content)


if __name__ == "__main__":
	"""
	Use this section for generating the splits files (you shouldn't need to 
	run this -- think carefully about what you are doing).
	"""
	parser: argparse.ArgumentParser = argparse.ArgumentParser()

	parser.add_argument(
		'--data_path', type=str, default='../data/logs/', 
		help='path for data jsons'
	)
	parser.add_argument(
		'--gold_configs_dir', type=str, default='../data/gold-configurations/', 
		help='path for gold config xmls'
	)
	parser.add_argument(
		'--aug_data_dir', type=str, default='../data/augmented/', 
		help='path for aug data'
	)
	parser.add_argument(
		'--seed', type=int, default=1234, 
		help='random seed'
	)

	args: argparse.Namespace = parser.parse_args()

	initialize_rngs(args.seed, torch.cuda.is_available())

	# get_data_splits(args)

	get_augmented_data_splits(
		os.path.join(args.aug_data_dir, "logs"),
		os.path.join(args.aug_data_dir, "gold-configurations"),
		os.path.join(args.data_path, "splits.json")
	)
