classdef ReplayBuffer < handle
%REPLAYBUFFER 经验回放池
%   存储状态、动作、奖励、下一状态以及约束相关信息，以支持批量采样。

    properties
        state_dim
        action_dim
        capacity
        buffer
        position
        size
    end

    methods
        function obj = ReplayBuffer(state_dim, action_dim, capacity)
            obj.state_dim = state_dim;
            obj.action_dim = action_dim;
            obj.capacity = capacity;
            obj.buffer = struct('state', zeros(capacity, state_dim), ...
                'action', zeros(capacity, action_dim), 'reward', zeros(capacity,1), ...
                'next_state', zeros(capacity, state_dim), 'done', zeros(capacity,1), ...
                'r_eq', zeros(capacity,1), 'violation_vec', zeros(capacity,4), ...
                'dual_vec', zeros(capacity,5), 'l_aug', zeros(capacity,1));
            obj.position = 1;
            obj.size = 0;
        end

        function add(obj, state, action, reward, next_state, done, r_eq, violation_vec, dual_vec, l_aug)
            idx = obj.position;
            obj.buffer.state(idx,:) = state;
            obj.buffer.action(idx,:) = action;
            obj.buffer.reward(idx) = reward;
            obj.buffer.next_state(idx,:) = next_state;
            obj.buffer.done(idx) = done;
            obj.buffer.r_eq(idx) = r_eq;
            obj.buffer.violation_vec(idx,:) = violation_vec;
            obj.buffer.dual_vec(idx,:) = dual_vec;
            obj.buffer.l_aug(idx) = l_aug;

            obj.position = obj.position + 1;
            if obj.position > obj.capacity
                obj.position = 1;
            end
            obj.size = min(obj.size + 1, obj.capacity);
        end

        function batch = sample(obj, batch_size)
            idx = randi(obj.size, batch_size, 1);
            batch.state = obj.buffer.state(idx,:);
            batch.action = obj.buffer.action(idx,:);
            batch.reward = obj.buffer.reward(idx);
            batch.next_state = obj.buffer.next_state(idx,:);
            batch.done = obj.buffer.done(idx);
            batch.r_eq = obj.buffer.r_eq(idx);
            batch.violation_vec = obj.buffer.violation_vec(idx,:);
            batch.dual_vec = obj.buffer.dual_vec(idx,:);
            batch.l_aug = obj.buffer.l_aug(idx);
        end
    end
end

