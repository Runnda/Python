classdef AgentTD3PD < handle
%AGENTTD3PD 带原始-对偶增广拉格朗日的TD3智能体
%   包含 Actor、Critic1、Critic2 及其 target 网络，负责策略评估与改进。

    properties
        state_dim
        action_dim
        action_bounds
        gamma
        tau
        actor_lr
        critic_lr
        policy_delay
        target_policy_noise
        noise_clip
        batch_size

        actor
        critic1
        critic2
        target_actor
        target_critic1
        target_critic2

        actor_trailing_inputs
        critic_trailing_inputs

        update_step
    end

    methods
        function obj = AgentTD3PD(state_dim, action_dim, action_bounds, gamma, tau, ...
                actor_lr, critic_lr, policy_delay, target_policy_noise, noise_clip, batch_size)
            obj.state_dim = state_dim;
            obj.action_dim = action_dim;
            obj.action_bounds = action_bounds;
            obj.gamma = gamma;
            obj.tau = tau;
            obj.actor_lr = actor_lr;
            obj.critic_lr = critic_lr;
            obj.policy_delay = policy_delay;
            obj.target_policy_noise = target_policy_noise;
            obj.noise_clip = noise_clip;
            obj.batch_size = batch_size;

            obj.actor = obj.buildActor(state_dim, action_dim);
            obj.target_actor = obj.buildActor(state_dim, action_dim);
            obj.target_actor = dlupdate(@(~, w) w, obj.target_actor, obj.actor.Learnables);

            obj.critic1 = obj.buildCritic(state_dim, action_dim);
            obj.target_critic1 = obj.buildCritic(state_dim, action_dim);
            obj.target_critic1 = dlupdate(@(~, w) w, obj.target_critic1, obj.critic1.Learnables);

            obj.critic2 = obj.buildCritic(state_dim, action_dim);
            obj.target_critic2 = obj.buildCritic(state_dim, action_dim);
            obj.target_critic2 = dlupdate(@(~, w) w, obj.target_critic2, obj.critic2.Learnables);

            obj.update_step = 0;
        end

        function actor = buildActor(~, state_dim, action_dim)
            layers = [
                featureInputLayer(state_dim, 'Name','state')
                fullyConnectedLayer(128, 'Name','fc1')
                reluLayer('Name','relu1')
                fullyConnectedLayer(128, 'Name','fc2')
                reluLayer('Name','relu2')
                fullyConnectedLayer(action_dim, 'Name','fc3')
                tanhLayer('Name','tanh')
            ];
            actor = dlnetwork(layerGraph(layers));
        end

        function critic = buildCritic(~, state_dim, action_dim)
            layers = [
                featureInputLayer(state_dim + action_dim, 'Name','sa_input')
                fullyConnectedLayer(256, 'Name','fc1')
                reluLayer('Name','relu1')
                fullyConnectedLayer(256, 'Name','fc2')
                reluLayer('Name','relu2')
                fullyConnectedLayer(1, 'Name','value')
            ];
            critic = dlnetwork(layerGraph(layers));
        end

        function action = selectAction(obj, state)
            dl_state = dlarray(state', 'CB');
            dl_action = predict(obj.actor, dl_state);
            action_tanh = extractdata(dl_action)';
            % 将 tanh 输出映射到动作范围
            action = obj.scaleAction(action_tanh);
        end

        function action = scaleAction(obj, action_tanh)
            min_a = obj.action_bounds.min;
            max_a = obj.action_bounds.max;
            action = (action_tanh + 1) ./ 2 .* (max_a - min_a) + min_a;
        end

        function action_tanh = unscaleAction(obj, action)
            min_a = obj.action_bounds.min;
            max_a = obj.action_bounds.max;
            action_tanh = 2 * (action - min_a) ./ (max_a - min_a) - 1;
        end

        function updateCritics(obj, batch, env)
            obj.update_step = obj.update_step + 1;
            state = dlarray(batch.state', 'CB');
            action = dlarray(batch.action', 'CB');
            reward = dlarray(batch.reward', 'CB');
            next_state = dlarray(batch.next_state', 'CB');
            done = dlarray(double(batch.done)', 'CB');

            noise = obj.target_policy_noise * randn(size(extractdata(action)));
            noise = min(obj.noise_clip, max(-obj.noise_clip, noise));

            next_action_tanh = predict(obj.target_actor, next_state);
            bounds = env.getActionBounds();
            next_action = obj.scaleAction(extractdata(next_action_tanh)') + noise';
            next_action = max(bounds.min, min(bounds.max, next_action));
            next_action = dlarray(next_action', 'CB');

            sa_next = [next_state; next_action];
            target_q1 = predict(obj.target_critic1, sa_next);
            target_q2 = predict(obj.target_critic2, sa_next);
            target_q = min(target_q1, target_q2);
            y = reward + obj.gamma * (1 - done) .* target_q;

            % Critic1 更新
            sa = [state; action];
            [loss1, gradients1] = dlfeval(@(net, sa, y) obj.criticLoss(net, sa, y), obj.critic1, sa, y);
            obj.critic1 = dlupdate(@(w,g) w - obj.critic_lr * g, obj.critic1, gradients1);

            % Critic2 更新
            [loss2, gradients2] = dlfeval(@(net, sa, y) obj.criticLoss(net, sa, y), obj.critic2, sa, y);
            obj.critic2 = dlupdate(@(w,g) w - obj.critic_lr * g, obj.critic2, gradients2);

            fprintf('    Critic update step %d: loss1=%.4f, loss2=%.4f\n', obj.update_step, extractdata(loss1), extractdata(loss2));
        end

        function step = getUpdateStep(obj)
            step = obj.update_step;
        end

        function updateActorWithAugmented(obj, batch, env)
            state = dlarray(batch.state', 'CB');
            dual = batch.dual_vec;
            [loss, gradients] = dlfeval(@(actor_net, state_batch, dual_batch) obj.actorLoss(actor_net, state_batch, dual_batch, env), obj.actor, state, dual);
            obj.actor = dlupdate(@(w,g) w - obj.actor_lr * g, obj.actor, gradients);
            fprintf('    Actor更新 (L_aug最小化): loss=%.4f\n', extractdata(loss));
        end

        function softUpdateTargets(obj)
            obj.target_actor = dlupdate(@(target_w, w) (1-obj.tau)*target_w + obj.tau*w, obj.target_actor, obj.actor.Learnables);
            obj.target_critic1 = dlupdate(@(target_w, w) (1-obj.tau)*target_w + obj.tau*w, obj.target_critic1, obj.critic1.Learnables);
            obj.target_critic2 = dlupdate(@(target_w, w) (1-obj.tau)*target_w + obj.tau*w, obj.target_critic2, obj.critic2.Learnables);
        end
    end

    methods (Access = private)
        function [loss, gradients] = criticLoss(~, net, sa, y)
            q_pred = predict(net, sa);
            loss = mean((q_pred - y).^2);
            gradients = dlgradient(loss, net.Learnables);
        end

        function [loss, gradients] = actorLoss(obj, actor_net, state_batch, dual_batch, env)
            action_tanh = predict(actor_net, state_batch);
            action = obj.scaleAction(extractdata(action_tanh)');
            state = extractdata(state_batch)';
            if isa(dual_batch, 'dlarray')
                dual_data = gather(extractdata(dual_batch))';
            else
                dual_data = dual_batch;
            end
            if size(dual_data,1) ~= size(state,1)
                dual_data = dual_data';
            end
            laug_terms = env.evaluateAugmentedTerms(state, action, dual_data);
            laug_terms_dl = dlarray(laug_terms', 'CB');
            loss = mean(laug_terms_dl);
            gradients = dlgradient(loss, actor_net.Learnables);
        end
    end
end


