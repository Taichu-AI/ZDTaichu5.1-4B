"""Private read-only diagnostics of unchanged native success predicates.
No coordinates, predicate numeric measurements, or calls to physics are emitted.
Never used to decide native task success; native reward progression stays untouched.
"""
import copy, hashlib, inspect, json, math
from pathlib import Path
SUPPORTED={'align_blocks', 'hang_mugs', 'organize_table', 'classify_objects_by_language', 'pour_liquid_into_cup', 'sweep_blocks', 'deposit_coin', 'make_kong', 'classify_objects', 'cover_blocks', 'arrange_largest_number', 'general_pickup', 'stack_bowls', 'fasten_screws', 'pack_objects_into_box', 'fold_clothes', 'insert_tubes', 'fill_pen_holder', 'build_tower', 'store_laptop_and_headphones', 'push_T', 'stack_blocks_by_language', 'put_bottles_into_dustbin', 'swap_blocks', 'sort_nesting_dolls_by_size', 'stack_blocks', 'store_tools_in_toolbox', 'plug_in_charger', 'pour_balls_into_vase', 'fill_egg_holder', 'make_toast', 'play_stacking_toy', 'insert_key'}
# New tasks use a separate source-bound recorded-condition contract. This is
# NOT native capture/restore admission and does not enlarge the PURE allowlist.
# Values are the frozen native-v1 task-file bytes audited in full-seed01.
SOURCE_BOUND_TASKS = {'arrange_largest_number_random': '01757509978663bf7c0c95059e8ae18d45b8fe0953f6b54540e2bd6bf141182e', 'fold_clothes_random': '9e40abe3f7201a8c13961edc1ca8075260c315584d3d6b93fa1df966d13d1e88', 'hang_mugs_random': 'ebfa4a95deb954aa7a9063a07fe366cb5ea1835d3f52342b10d531225dfeee92', 'imitate_sorting_sequence': '18400cb3c5f5103492819df2dcdf05a77916106e8a503cb62b4ee6cdbaa9305b', 'make_toast_random': '69fb879b89e98f7369971834eb6d1b95c5a65f5ffe978b2cffae0b12c6b756ca', 'match_and_pick_from_conveyor': '53110b8a0c971bd3ae8878bfb7d0dcd9626bd9b610d4e7fc91772313b435a5c0', 'pack_objects_into_box_random': '4db259a1b97cdcc39ebc9794244fadc79d31c4ae64069c9b11a233356fcb655c', 'pick_from_conveyor_by_image': 'a0d29576d0aab8232d2fd3ebcc8c510e81c70b4cc04602a5be3e99ee2275e01d', 'play_Xylophone': 'b7a4b0bc0457bcf55d714ca1867476fc4aabc53084adfc78d3ff5d1437bf7847', 'play_tic_tac_toe': '8f75ebfe55c997ad9bd3b342db46e843e87397db94356f31cadcbe0cb483bca7', 'pour_by_language': 'f7a15a7fca2c649a7918d68960ede27e667f409a339b668dd9876db890724cfb', 'pour_liquid_into_cup_random': 'a1c4097b6e34b2c62885b3a9c7d2584a93d9e296dc41d311a80c2e6d541d53af', 'press_by_number': '1bb8443dd946d3ac7a3938f29c98a9dd37108ad64d742db0da9259706baabba2', 'push_T_random': 'dc8d9c8e0d2e8dfffa2b7d433a8278c0eaf707cc4861b15035364c2e70061dab', 'solve_equation': 'e287a2f36b82b28e8ca7824f63b1b723b02972ea6dfc115ff32b2882729751f7', 'sort_nesting_dolls_by_size_random': 'b793ab5bd32bd2c10bd46874440904837f9c4e290e7508b06426e2e96425709a', 'stack_blocks_random': '19d4e5cd693e068ad64de75cbcd24977ab8d39e22fa17362a391dcd733bc9bb5', 'stack_bowls_random': 'a0e20469eb44a9ee98650d09386814c1df5264c68ec139f06aabf0c86f092514', 'store_laptop_and_headphones_random': '58c3c5113054a379214d64ae406ed8dde99603cf684ce9cd8c7bcb72ed334382', 'swap_T': '57fc289b3957caa454e1d8e005e3a57c973d6ab40121845c94799e61e4bfafdf', 'sweep_blocks_random': '68b6127038322cf001d5f614060b8a1d96e64a49efddfcdcae91127d5c206bc5'}

def task_admission(env):
 task=env.task_name
 if task in SUPPORTED:return dict(admitted=True,mode='legacy-pure-task-v1')
 expected=SOURCE_BOUND_TASKS.get(task)
 if expected is None:return dict(admitted=False,reason='task not admitted to pure diagnostic contract')
 try:
  record=source_record(env.run_reward)
 except (OSError,TypeError,ValueError) as exc:return dict(admitted=False,reason='task source unavailable: '+type(exc).__name__)
 if record['sha256']!=expected:return dict(admitted=False,reason='task source SHA differs from frozen recorded-condition admission',expected_task_sha256=expected,actual_task_sha256=record['sha256'])
 return dict(admitted=True,mode='source-bound-recorded-conditions-v2',task_source=record,expected_task_sha256=expected,native_preflight_validated=False,unknown_leaf_policy='Never execute unadmitted or callable leaves; temporal trigger/history outcomes remain unknown')

PURE={'is_functional_point_lower_than_root_point', 'is_all_gripper_open', 'is_A_not_covered_by_any_of_B', 'is_A_in_B', 'is_A_xy_distance_close_to_pos', 'is_garment_line_intersection_angle_less_than_threshold', 'is_A_covered_by_any_of_B', 'is_N_A_in_B', 'is_garment_pointA_close_to_pointB_by_x_range', 'is_A_point_above_B_point_by_z_range', 'is_in_line', 'is_qpos_close', 'is_A_up_B', 'is_A_functional_point_close_to_B_functional_point', 'is_pointA_close_to_pointB', 'is_not_lift', 'is_axis_up', 'is_A_on_B_bottom', 'is_axis_aligned', 'is_A_on_B_left', 'all_robot_back_to_origin', 'is_joint_position_below_ratio', 'is_all_pointA_in_B_functional_bbox', 'is_A_bbox_cover_rect_region', 'is_all_A_z_lower_than_B_bbox_zmax', 'is_all_A_in_B', 'is_robot_not_back_to_origin', 'is_labels_axis_difference_in_range', 'is_joint_position_above_ratio', 'is_garment_pointA_close_to_pointB_by_y_range', 'is_AB_xy_distance_within_threshold', 'is_pointA_in_B_functional_bbox', 'is_lift', 'is_A_bbox_in_B_bbox', 'is_A_depth_in_B', 'is_all_A_in_B_support_circle', 'is_stacked', 'is_A_functional_point_in_B_bbox', 'is_not_any_A_in_B'}
IDENTITY_KEYS={'label','label_A','label_B','labels','point_A','point_B','arm_tag','line_A','line_B'}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def source_record(function):
 path=Path(inspect.getsourcefile(function)).resolve()
 return {'path':str(path),'sha256':sha(path),'function':function.__qualname__}
def clone(value):
 if callable(value):return value
 if isinstance(value,dict):return {k:clone(v) for k,v in value.items()}
 if isinstance(value,list):return [clone(v) for v in value]
 if isinstance(value,tuple):return tuple(clone(v) for v in value)
 return copy.deepcopy(value)
def has_callable(value):
 if callable(value):return True
 if isinstance(value,dict):return any(has_callable(k) or has_callable(v) for k,v in value.items())
 if isinstance(value,(list,tuple)):return any(has_callable(v) for v in value)
 return False
def canonical(value):
 if callable(value):return {'native_callable':getattr(value,'__qualname__',type(value).__name__)}
 if isinstance(value,dict):return {k:canonical(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [canonical(v) for v in value]
 if hasattr(value,'tolist'):return value.tolist()
 return value
def definitions(env):
 if not hasattr(env.reward_manager,'_private_condition_definitions'):
  raise RuntimeError('registration-time condition capture absent; never rerun task setup')
 return clone([x for x in env.reward_manager._private_condition_definitions if x.get('env_index') in (None,0)])

def evaluate(env):
 """Return endpoint conditions, not a counterfactual/historical trigger success label."""
 task=env.task_name;step=int(env.take_action_cnt[0])
 base=dict(schema='private-native-condition-diagnostics-v1',task=task,native_step=step,
           private=True,model_visible=False,judge_visible=False,dynamic_coordinates_included=False,
           official_success_override=False,cell_index=None,cell_mapping='host checkpoint must bind native_step separately')
 admission=task_admission(env)
 if not admission['admitted']:return dict(base,available=False,coverage='unsupported',task_admission=admission,reason=admission['reason'])
 base['task_admission']=admission
 rm=env.reward_manager;parser=rm.func_parser
 # These are the only parser/manager bookkeeping fields modified by the admitted predicates/call wrapper.
 saved={k:copy.deepcopy(getattr(parser,k)) for k in ('pre_state','joint_ratio_transition_state','_failure_measurements') if hasattr(parser,k)}
 missing=[k for k in ('pre_state','joint_ratio_transition_state','_failure_measurements') if not hasattr(parser,k)]
 last=copy.deepcopy(rm._last_condition_failure)
 sim=getattr(getattr(env,'sim',None),'sim',None);time_before=getattr(sim,'current_time',None)
 manager_fields=('check_list','final_check_list','trigger_check_list','query_list','trigger_query_list','_stage','_failure')
 manager_saved={k:clone(getattr(rm,k)) for k in manager_fields if hasattr(rm,k)}
 manager_missing=[k for k in manager_fields if not hasattr(rm,k)]
 queue_before=canonical(manager_saved)
 env_fields=('success','end_flag')
 env_saved={k:clone(getattr(env,k)) for k in env_fields if hasattr(env,k)}
 env_missing=[k for k in env_fields if not hasattr(env,k)]
 rows=[];sources=[source_record(env.run_reward),source_record(type(rm).check_once),source_record(type(rm).call_func_parser)]
 def leaf(spec,group,path,role):
  if not (isinstance(spec,tuple) and len(spec)==2 and isinstance(spec[0],str) and isinstance(spec[1],dict)):
   return dict(status='unknown',reason='unsupported native predicate shape')
  name,args=spec;identity={k:canonical(v) for k,v in args.items() if k in IDENTITY_KEYS and not callable(v)}
  identifier=hashlib.sha256(json.dumps(canonical([group,path,role,name,args]),sort_keys=True).encode()).hexdigest()
  item=dict(condition_id=identifier,predicate=name,identity=identity,group=group,path=path,role=role,status='unknown')
  if name not in PURE:item['reason']='predicate not admitted as read-only';rows.append(item);return item
  if has_callable(args):
   item['reason']='callable predicate arguments are not admitted as read-only'
   rows.append(item);return item
  try:
   function=getattr(parser,name);sources.append(source_record(function))
   value=rm.call_func_parser(clone(spec),0)
   # Native tuple evaluation uses reward >= 1. No thresholds are reimplemented here.
   if value is None or not math.isfinite(float(value)):item['reason']='native predicate returned no finite result'
   elif float(value) not in (0.0,1.0):item['reason']='nonbinary native result requires explicit operator semantics'
   else:item['status']='pass' if float(value)==1 else 'fail'
  except Exception as error:item['reason']='native predicate exception: '+type(error).__name__
  rows.append(item);return item
 def node(spec,group,path,role,op='or'):
  if isinstance(spec,tuple):return leaf(spec,group,path,role)
  if not isinstance(spec,list):return dict(status='unknown',reason='unsupported compound shape')
  children=[node(s,group,path+[i],role,'and' if op=='or' else 'or') for i,s in enumerate(spec)]
  states=[x['status'] for x in children]
  if op=='and':status='fail' if 'fail' in states else 'unknown' if 'unknown' in states else 'pass'
  else:status='pass' if 'pass' in states else 'unknown' if 'unknown' in states else 'fail'
  return dict(operator=op,status=status,children=children)
 try:
  groups=definitions(env);results=[]
  for index,g in enumerate(groups):
   # Native manager iterates registration's outer list as AND; nested list starts OR.
   result=dict(index=index,kind=g['kind'],requirements=node(g['checks'],index,[],g.get('role','success'),'and'))
   if g['kind'] in ('trigger_check','trigger_query'):
    result.update(trigger_mode=g['trigger_mode'],trigger_conditions=node(g['conditions'],index,[],'trigger','and'),historical_trigger_result='unknown',meaning='Current predicate states are not a fresh rising-edge event and not official historical trigger success.')
   results.append(result)
  unknown=any(r['status']=='unknown' for r in rows)
  base.update(available=True,coverage='partial' if unknown else 'complete',conditions=rows,failures=[r['condition_id'] for r in rows if r['status']=='fail'],unknown=[r['condition_id'] for r in rows if r['status']=='unknown'],groups=results,coverage_scope='current original registered success/failure-query predicate leaves; historical stage/query/trigger outcome remains unknown',official_terminal_success='not recomputed',source_files=list({x['path']:x for x in sources}.values()))
 finally:
  for k,v in saved.items():setattr(parser,k,v)
  for k in missing:
   if hasattr(parser,k):delattr(parser,k)
  rm._last_condition_failure=last
  manager_changed=any(not hasattr(rm,k) or canonical(getattr(rm,k))!=v for k,v in queue_before.items()) or any(hasattr(rm,k) for k in manager_missing)
  env_changed=any(not hasattr(env,k) or canonical(getattr(env,k))!=canonical(v) for k,v in env_saved.items()) or any(hasattr(env,k) for k in env_missing)
  # Fail closed after restoring bookkeeping; a rejected diagnostic must not
  # leave native reward queues or terminal flags changed for the Actor.
  if manager_changed:
   for k,v in manager_saved.items():setattr(rm,k,clone(v))
   for k in manager_missing:
    if hasattr(rm,k):delattr(rm,k)
  if env_changed:
   for k,v in env_saved.items():setattr(env,k,clone(v))
   for k in env_missing:
    if hasattr(env,k):delattr(env,k)
  if manager_changed or env_changed:raise RuntimeError('diagnostic changed native evaluation bookkeeping')
  if int(env.take_action_cnt[0])!=step or getattr(sim,'current_time',None)!=time_before:raise RuntimeError('diagnostic advanced native state')
 return base

def write_private(env,path):
 path=Path(path)
 try:data=evaluate(env)
 except Exception as error:data=dict(schema='private-native-condition-diagnostics-v1',available=False,coverage='unknown',reason=type(error).__name__,private=True,model_visible=False,judge_visible=False)
 path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temp.chmod(0o600);temp.replace(path)
 return {'available':data.get('available',False),'sha256':sha(path)}

def bind_checkpoint(checkpoint):
 """Only private metadata is bound; no dynamic condition values enter public response."""
 snapshot=checkpoint.get('private_scene_snapshot') or {}
 if not snapshot.get('available'):return dict(available=False,reason='private snapshot absent; no fabricated historical diagnostics')
 p=Path(snapshot['path']).with_suffix('.criteria.private.json')
 if not p.exists():return dict(available=False,reason='diagnostics disabled or not captured')
 data=json.loads(p.read_text())
 if data.get('native_step')!=checkpoint.get('native_step'):
  return dict(available=False,reason='checkpoint/native diagnostic step mismatch')
 return dict(available=bool(data.get('available')),path=str(p),sha256=sha(p),checkpoint_index=checkpoint['index'],native_step=checkpoint['native_step'],coverage=data.get('coverage'),private=True,model_visible=False,judge_visible=False)
