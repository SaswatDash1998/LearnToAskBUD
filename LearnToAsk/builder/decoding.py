import re
import sys
import torch
import torch.nn as nn

sys.path.append('..')
from builder.diff import is_feasible_next_placement
from utils import details2struct, is_feasible_next_removal, label2details
from utils import BuilderActionExample


def is_feasible_action(
	built_config_post_last_action: list, 
	new_action_label: str
) -> bool:
	"""
	Given the built config of the previous action and the label of the next,
	determines if the next action is feasible.

	Args:
		built_config_post_last_action (list)
		next_action_label (str)

	Return:
		bool: True if feasible, False otherwise
	"""
	# new_action_label in 0-7624
	new_action: BuilderActionExample = details2struct(
		label2details.get(new_action_label)
	)

	if new_action.action != None:
		if new_action.action.action_type == "placement":
			return is_feasible_next_placement(
				block=new_action.action.block, 
				built_config=built_config_post_last_action, 
				extra_check=True
			)

		else:
			return is_feasible_next_removal(
				block=new_action.action.block, 
				built_config=built_config_post_last_action
			)

	else: # stop action
		return True


def update_built_config(
	built_config_post_last_action: list, 
	new_action_label: str
) -> list:
	"""
	Updates the input build config with the next action label.

	Args:
		built_config_post_last_action (list)
		new_action_label (str)

	Returns:
		list: new built config
	"""
	# TODO: see that logic is air tight == feasibility too
	# new_action_label in 0-7624
	new_action: BuilderActionExample = details2struct(
		label2details.get(new_action_label)
	)

	if new_action.action != None:
		if new_action.action.action_type == "placement":
			if is_feasible_next_placement(
				block=new_action.action.block, 
				built_config=built_config_post_last_action, 
				extra_check=True
			):
				new_built_config: list = (built_config_post_last_action + 
										  [new_action.action.block])

			else:
				new_built_config: list = built_config_post_last_action

		else:
			if is_feasible_next_removal(
				block=new_action.action.block, 
				built_config=built_config_post_last_action
			):
				new_built_config: list = list(filter(
					lambda block: (block["x"] != new_action.action.block["x"] or 
								   block["y"] != new_action.action.block["y"] or 
								   block["z"] != new_action.action.block["z"]),
					built_config_post_last_action
				))

			else:
				new_built_config: list = built_config_post_last_action

	else: # stop action
		new_built_config: list = built_config_post_last_action

	return new_built_config


def update_action_history(
	action_history_post_last_action: list, 
	new_action_label: str, 
	built_config_post_last_action: list
) -> list:
	"""
	Given the action history and built config for the last action, as well as 
	the label for the new action, updates the action history.

	Args:
		action_history_post_last_action (list)
		new_action_label (str)
		built_config_post_last_action (list)

	Returns:
		list: updated action history
	"""
	# new_action_label in 0-7624
	new_action: BuilderActionExample = details2struct(
		label2details.get(new_action_label)
	)

	if new_action.action != None:
		if new_action.action.action_type == "placement":
			if is_feasible_next_placement(
				block=new_action.action.block, 
				built_config=built_config_post_last_action, 
				extra_check=True
			):
				new_action_history: list = (action_history_post_last_action + 
									 	   [new_action.action])
			
			else:
				new_action_history: list = action_history_post_last_action
		
		else:
			if is_feasible_next_removal(
				block=new_action.action.block, 
				built_config=built_config_post_last_action
			):
				new_action_history: list = (action_history_post_last_action + 
										   [new_action.action])
			
			else:
				new_action_history: list = action_history_post_last_action

		# TODO: check use of extra parens in data loader, color can be None 
		# for removals
	
	else: 
		# stop action
		new_action_history: list = action_history_post_last_action + [None] 
		# TODO: replace None?

	return new_action_history
