classdef EnvEMS < handle
%ENVEMS 综合能源系统环境
%   负责状态转移、约束投影、奖励计算以及原始-对偶约束残差评估。
%   step 函数的流程严格按照任务 §9 描述：
%       1) 读取输入；2) 裁剪/投影动作；3) 电池互斥处理；4) 计算等式残差；
%       5) 计算不等式违约；6) 更新 SOC；7) 计算成本与奖励；8) 返回状态及日志。

    properties
        T
        wind_cf
        pv_cf
        load
        loadH

        cap_wind
        cap_pv
        cap_coal
        cap_batt_p
        cap_batt_e
        cap_elz_p

        eta_ch
        eta_dis
        soc_min
        soc_max

        c_coal
        c_batt_cyc
        c_curt
        c_dump
        c_h2_unmet

        alpha_eq
        alpha_elz
        alpha_mutual
        alpha_soc

        rho_eq
        rho_elz
        rho_mutual
        rho_soc

        current_step
        soc
        lambda_vec
        mu_elz_vec
        mu_mutual_vec
        mu_soc_hi_vec
        mu_soc_lo_vec

        history
        lambda_history
        mu_elz_history
        mu_mutual_history
        mu_soc_hi_history
        mu_soc_lo_history

        last_action
    end

    methods
        function obj = EnvEMS(T, wind_cf, pv_cf, load, loadH, ...
                cap_wind, cap_pv, cap_coal, cap_batt_p, cap_batt_e, cap_elz_p, ...
                eta_ch, eta_dis, soc_min, soc_max, ...
                c_coal, c_batt_cyc, c_curt, c_dump, c_h2_unmet, ...
                alpha_eq, alpha_elz, alpha_mutual, alpha_soc, ...
                rho_eq, rho_elz, rho_mutual, rho_soc)
            obj.T = T;
            obj.wind_cf = wind_cf;
            obj.pv_cf = pv_cf;
            obj.load = load;
            obj.loadH = loadH;
            obj.cap_wind = cap_wind;
            obj.cap_pv = cap_pv;
            obj.cap_coal = cap_coal;
            obj.cap_batt_p = cap_batt_p;
            obj.cap_batt_e = cap_batt_e;
            obj.cap_elz_p = cap_elz_p;
            obj.eta_ch = eta_ch;
            obj.eta_dis = eta_dis;
            obj.soc_min = soc_min;
            obj.soc_max = soc_max;
            obj.c_coal = c_coal;
            obj.c_batt_cyc = c_batt_cyc;
            obj.c_curt = c_curt;
            obj.c_dump = c_dump;
            obj.c_h2_unmet = c_h2_unmet;
            obj.alpha_eq = alpha_eq;
            obj.alpha_elz = alpha_elz;
            obj.alpha_mutual = alpha_mutual;
            obj.alpha_soc = alpha_soc;
            obj.rho_eq = rho_eq;
            obj.rho_elz = rho_elz;
            obj.rho_mutual = rho_mutual;
            obj.rho_soc = rho_soc;

            obj.lambda_vec = zeros(T,1);
            obj.mu_elz_vec = zeros(T,1);
            obj.mu_mutual_vec = zeros(T,1);
            obj.mu_soc_hi_vec = zeros(T,1);
            obj.mu_soc_lo_vec = zeros(T,1);

            obj.lambda_history = [];
            obj.mu_elz_history = [];
            obj.mu_mutual_history = [];
            obj.mu_soc_hi_history = [];
            obj.mu_soc_lo_history = [];

            obj.history = struct('p_wind', zeros(T,1), 'p_pv', zeros(T,1), ...
                'p_coal', zeros(T,1), 'p_batt_ch', zeros(T,1), 'p_batt_dis', zeros(T,1), ...
                'p_elz', zeros(T,1), 'soc', zeros(T,1), 'r_eq', zeros(T,1), ...
                'vio_elz', zeros(T,1), 'vio_mutual', zeros(T,1), 'lambda', zeros(T,1), ...
                'mu_elz', zeros(T,1), 'mu_mutual', zeros(T,1));

            obj.last_action = zeros(1, obj.getActionDim());
            obj.resetEpisode();
        end

        function resetEpisode(obj)
            obj.current_step = 1;
            obj.soc = 0.5 * (obj.soc_min + obj.soc_max);
            obj.history.p_wind(:) = 0;
            obj.history.p_pv(:) = 0;
            obj.history.p_coal(:) = 0;
            obj.history.p_batt_ch(:) = 0;
            obj.history.p_batt_dis(:) = 0;
            obj.history.p_elz(:) = 0;
            obj.history.soc(:) = obj.soc;
            obj.history.r_eq(:) = 0;
            obj.history.vio_elz(:) = 0;
            obj.history.vio_mutual(:) = 0;
            obj.history.lambda(:) = 0;
            obj.history.mu_elz(:) = 0;
            obj.history.mu_mutual(:) = 0;
            obj.last_action = zeros(1, obj.getActionDim());
        end

        function state = getState(obj)
            t = obj.current_step;
            t_mod_24 = mod(t-1, 24);
            p_wind_t = obj.wind_cf(t) * obj.cap_wind;
            p_pv_t = obj.pv_cf(t) * obj.cap_pv;
            load_t = obj.load(t);
            loadH_t = obj.loadH(t);
            state = [obj.soc, p_wind_t, p_pv_t, load_t, loadH_t, t_mod_24, obj.last_action];
        end

        function dim = getStateDim(obj)
            dim = 6 + obj.getActionDim();
        end

        function dim = getActionDim(obj)
            dim = 6; % [p_coal, p_batt_ch, p_batt_dis, p_elz, curt_wind, curt_pv]
        end

        function bounds = getActionBounds(obj)
            % 最小与最大动作，用于 Actor 输出缩放
            bounds.min = zeros(1, obj.getActionDim());
            bounds.max = [obj.cap_coal, obj.cap_batt_p, obj.cap_batt_p, obj.cap_elz_p, ...
                obj.cap_wind, obj.cap_pv];
        end

        function action = sampleRandomAction(obj)
            b = obj.getActionBounds();
            action = b.min + (b.max - b.min) .* rand(1, obj.getActionDim());
        end

        function [next_state, reward_t, info] = step(obj, action)
            % 环境步进函数：执行动作并返回下一状态、奖励和详细日志。
            t = obj.current_step;
            done = (t == obj.T);

            % 1) 读取外部输入
            p_wind_t = obj.wind_cf(t) * obj.cap_wind;
            p_pv_t = obj.pv_cf(t) * obj.cap_pv;
            load_t = obj.load(t);
            loadH_t = obj.loadH(t);

            % 2) 裁剪/投影动作到物理范围
            bounds = obj.getActionBounds();
            action = max(bounds.min, min(bounds.max, action));
            p_coal = action(1);
            p_batt_ch = action(2);
            p_batt_dis = action(3);
            p_elz = action(4);
            p_curt_wind = min(action(5), p_wind_t);
            p_curt_pv = min(action(6), p_pv_t);

            % 3) 电池互斥处理（投影法：较大功率保留，另一个清零）
            if p_batt_ch >= p_batt_dis
                p_batt_dis = 0;
            else
                p_batt_ch = 0;
            end

            % 计算弃风弃光后的有效出力
            p_wind_eff = p_wind_t - p_curt_wind;
            p_pv_eff = p_pv_t - p_curt_pv;

            % 4) 计算功率平衡等式残差
            net_supply = p_wind_eff + p_pv_eff + p_coal + p_batt_dis - p_batt_ch;
            demand = load_t + p_elz;
            p_dump = max(0, net_supply - demand); % 安全泄放/弃电
            r_eq = net_supply - demand - p_dump;

            % 5) 计算不等式违约
            vio_elz = max(0, p_elz - (p_wind_eff + p_pv_eff));
            vio_mutual = max(0, p_batt_ch * p_batt_dis);
            soc_temp = obj.soc + obj.eta_ch * p_batt_ch - (p_batt_dis / obj.eta_dis);
            vio_soc_hi = max(0, soc_temp - obj.soc_max);
            vio_soc_lo = max(0, obj.soc_min - soc_temp);

            vio_bounds = [max(0, p_coal - obj.cap_coal), max(0, -p_coal), ...
                max(0, p_batt_ch - obj.cap_batt_p), max(0, -p_batt_ch), ...
                max(0, p_batt_dis - obj.cap_batt_p), max(0, -p_batt_dis), ...
                max(0, p_elz - obj.cap_elz_p), max(0, -p_elz), ...
                max(0, -p_curt_wind), max(0, -p_curt_pv)]; %#ok<NBRAK>

            vio_vec = [vio_elz, vio_mutual, vio_soc_hi, vio_soc_lo, vio_bounds];

            % 6) 更新 SOC 并裁剪到边界
            obj.soc = min(obj.soc_max, max(obj.soc_min, soc_temp));

            % 7) 计算成本与奖励
            h2_unmet = max(0, loadH_t - p_elz);
            cost = obj.c_coal * p_coal ...
                + obj.c_batt_cyc * (p_batt_ch + p_batt_dis) ...
                + obj.c_curt * (p_curt_wind + p_curt_pv) ...
                + obj.c_dump * p_dump ...
                + obj.c_h2_unmet * h2_unmet;
            reward_t = -cost;

            % 对偶变量当前值
            lambda_t = obj.lambda_vec(t);
            mu_elz_t = obj.mu_elz_vec(t);
            mu_mutual_t = obj.mu_mutual_vec(t);
            mu_soc_hi_t = obj.mu_soc_hi_vec(t);
            mu_soc_lo_t = obj.mu_soc_lo_vec(t);

            % 增广拉格朗日项
            L_aug = -reward_t ...
                + lambda_t * r_eq ...
                + mu_elz_t * vio_elz ...
                + mu_mutual_t * vio_mutual ...
                + mu_soc_hi_t * vio_soc_hi ...
                + mu_soc_lo_t * vio_soc_lo ...
                + 0.5 * obj.alpha_eq * (r_eq^2) ...
                + 0.5 * obj.alpha_elz * (vio_elz^2) ...
                + 0.5 * obj.alpha_mutual * (vio_mutual^2) ...
                + 0.5 * obj.alpha_soc * (vio_soc_hi^2 + vio_soc_lo^2) ...
                + 0.5 * obj.alpha_soc * (max(0, obj.soc - obj.soc_max)^2 + max(0, obj.soc_min - obj.soc)^2);

            % 记录历史
            obj.history.p_wind(t) = p_wind_eff;
            obj.history.p_pv(t) = p_pv_eff;
            obj.history.p_coal(t) = p_coal;
            obj.history.p_batt_ch(t) = p_batt_ch;
            obj.history.p_batt_dis(t) = p_batt_dis;
            obj.history.p_elz(t) = p_elz;
            obj.history.soc(t) = obj.soc;
            obj.history.r_eq(t) = r_eq;
            obj.history.vio_elz(t) = vio_elz;
            obj.history.vio_mutual(t) = vio_mutual;
            obj.history.lambda(t) = lambda_t;
            obj.history.mu_elz(t) = mu_elz_t;
            obj.history.mu_mutual(t) = mu_mutual_t;

            obj.last_action = [p_coal, p_batt_ch, p_batt_dis, p_elz, p_curt_wind, p_curt_pv];

            % 下一状态
            obj.current_step = obj.current_step + 1;
            if obj.current_step > obj.T
                next_state = zeros(size(obj.getState()));
            else
                next_state = obj.getState();
            end

            info = struct();
            info.next_state = next_state;
            info.reward = reward_t;
            info.done = done;
            info.r_eq = r_eq;
            info.violation_vec = [vio_elz, vio_mutual, vio_soc_hi, vio_soc_lo];
            info.dual_vec = [lambda_t, mu_elz_t, mu_mutual_t, mu_soc_hi_t, mu_soc_lo_t];
            info.cost = cost;
            info.action_applied = obj.last_action;
            info.lambda = lambda_t;
            info.mu_elz = mu_elz_t;
            info.mu_mutual = mu_mutual_t;
            info.mu_soc_hi = mu_soc_hi_t;
            info.mu_soc_lo = mu_soc_lo_t;
            info.l_aug = L_aug;
            info.p_dump = p_dump;
            info.h2_unmet = h2_unmet;
        end

        function dualUpdateEpochEnd(obj)
            % 基于整个回合的平均残差更新对偶变量
            r_eq_mean = mean(obj.history.r_eq);
            vio_elz_mean = mean(obj.history.vio_elz);
            vio_mutual_mean = mean(obj.history.vio_mutual);
            vio_soc_hi_mean = mean(max(0, obj.history.soc - obj.soc_max));
            vio_soc_lo_mean = mean(max(0, obj.soc_min - obj.history.soc));

            obj.lambda_vec = obj.lambda_vec + obj.rho_eq * r_eq_mean;
            obj.mu_elz_vec = max(0, obj.mu_elz_vec + obj.rho_elz * vio_elz_mean);
            obj.mu_mutual_vec = max(0, obj.mu_mutual_vec + obj.rho_mutual * vio_mutual_mean);
            obj.mu_soc_hi_vec = max(0, obj.mu_soc_hi_vec + obj.rho_soc * vio_soc_hi_mean);
            obj.mu_soc_lo_vec = max(0, obj.mu_soc_lo_vec + obj.rho_soc * vio_soc_lo_mean);

            obj.lambda_history = [obj.lambda_history; mean(obj.lambda_vec)];
            obj.mu_elz_history = [obj.mu_elz_history; mean(obj.mu_elz_vec)];
            obj.mu_mutual_history = [obj.mu_mutual_history; mean(obj.mu_mutual_vec)];
            obj.mu_soc_hi_history = [obj.mu_soc_hi_history; mean(obj.mu_soc_hi_vec)];
            obj.mu_soc_lo_history = [obj.mu_soc_lo_history; mean(obj.mu_soc_lo_vec)];
        end

        function snapshot = getSnapshot(obj, t)
            snapshot = struct('p_wind', obj.history.p_wind(t), ...
                'p_pv', obj.history.p_pv(t), 'p_coal', obj.history.p_coal(t), ...
                'p_batt_ch', obj.history.p_batt_ch(t), 'p_batt_dis', obj.history.p_batt_dis(t), ...
                'p_elz', obj.history.p_elz(t), 'soc', obj.history.soc(t), ...
                'r_eq', obj.history.r_eq(t), 'vio_elz', obj.history.vio_elz(t), ...
                'vio_mutual', obj.history.vio_mutual(t), 'lambda', obj.history.lambda(t), ...
                'mu_elz', obj.history.mu_elz(t), 'mu_mutual', obj.history.mu_mutual(t));
        end

        function plotEpisodeTrajectories(obj, episode_dir, episode, state_log, action_log, ...
                r_eq_log, vio_elz_log, vio_mutual_log, vio_soc_hi_log, vio_soc_lo_log, ...
                lambda_log, mu_elz_log, mu_mutual_log, mu_soc_hi_log, mu_soc_lo_log, laug_log)
            t = 1:obj.T;

            figure('visible','off');
            plot(t, obj.history.p_wind, 'DisplayName', '风电(MW)'); hold on;
            plot(t, obj.history.p_pv, 'DisplayName', '光伏(MW)');
            plot(t, obj.history.p_coal, 'DisplayName', '火电(MW)');
            plot(t, obj.history.p_batt_ch, 'DisplayName', '电池充电(MW)');
            plot(t, obj.history.p_batt_dis, 'DisplayName', '电池放电(MW)');
            plot(t, obj.history.p_elz, 'DisplayName', '电解槽(MW)');
            plot(t, obj.history.soc, 'DisplayName', 'SOC(MWh)');
            plot(t, obj.load, '--', 'DisplayName', '负荷(MW)');
            plot(t, obj.loadH, '--', 'DisplayName', '制氢负荷(MW)');
            xlabel('时间步 (h)'); ylabel('功率/MWh');
            title(sprintf('Episode %d 能量出力曲线', episode));
            legend('Location','bestoutside'); grid on;
            saveas(gcf, fullfile(episode_dir, 'trajectory_power.png'));
            close;

            figure('visible','off');
            plot(t, r_eq_log, 'DisplayName', '|r_{eq}|'); hold on;
            plot(t, vio_elz_log, 'DisplayName', '电解槽来源违约');
            plot(t, vio_mutual_log, 'DisplayName', '电池互斥违约');
            plot(t, vio_soc_hi_log, 'DisplayName', 'SOC上界违约');
            plot(t, vio_soc_lo_log, 'DisplayName', 'SOC下界违约');
            xlabel('时间步 (h)'); ylabel('违约值');
            title(sprintf('Episode %d 约束残差', episode));
            legend('Location','best'); grid on;
            saveas(gcf, fullfile(episode_dir, 'constraint_violation.png'));
            close;

            figure('visible','off');
            plot(t, lambda_log, 'DisplayName', '\lambda'); hold on;
            plot(t, mu_elz_log, 'DisplayName', '\mu_{elz}');
            plot(t, mu_mutual_log, 'DisplayName', '\mu_{mutual}');
            plot(t, mu_soc_hi_log, 'DisplayName', '\mu_{soc\_hi}');
            plot(t, mu_soc_lo_log, 'DisplayName', '\mu_{soc\_lo}');
            xlabel('时间步 (h)'); ylabel('对偶变量');
            title(sprintf('Episode %d 对偶变量轨迹', episode));
            legend('Location','best'); grid on;
            saveas(gcf, fullfile(episode_dir, 'dual_variables.png'));
            close;

            figure('visible','off');
            plot(t, laug_log, 'DisplayName', 'L_{aug}');
            xlabel('时间步 (h)'); ylabel('增广拉格朗日');
            title(sprintf('Episode %d L_{aug} 分布', episode));
            grid on; legend('show');
            saveas(gcf, fullfile(episode_dir, 'laug.png'));
            close;
        end

        function terms = evaluateAugmentedTerms(obj, state_batch, action_batch, dual_batch)
            % 用于 Actor 更新的增广拉格朗日项计算。
            batch_size = size(state_batch,1);
            terms = zeros(batch_size,1);
            for i = 1:batch_size
                s = state_batch(i,:);
                a = action_batch(i,:);
                dual = dual_batch(i,:);
                soc = s(1);
                p_wind = s(2);
                p_pv = s(3);
                load_t = s(4);
                loadH_t = s(5);
                lambda_t = dual(1);
                mu_elz_t = dual(2);
                mu_mutual_t = dual(3);
                mu_soc_hi_t = dual(4);
                mu_soc_lo_t = dual(5);
                % 约束与增广
                p_coal = a(1);
                p_batt_ch = a(2);
                p_batt_dis = a(3);
                p_elz = a(4);
                p_curt_wind = min(a(5), p_wind);
                p_curt_pv = min(a(6), p_pv);
                if p_batt_ch >= p_batt_dis
                    p_batt_dis = 0;
                else
                    p_batt_ch = 0;
                end
                p_wind_eff = p_wind - p_curt_wind;
                p_pv_eff = p_pv - p_curt_pv;
                net_supply = p_wind_eff + p_pv_eff + p_coal + p_batt_dis - p_batt_ch;
                demand = load_t + p_elz;
                p_dump = max(0, net_supply - demand);
                r_eq = net_supply - demand - p_dump;
                vio_elz = max(0, p_elz - (p_wind_eff + p_pv_eff));
                vio_mutual = max(0, p_batt_ch * p_batt_dis);
                soc_next = soc + obj.eta_ch * p_batt_ch - (p_batt_dis / obj.eta_dis);
                vio_soc_hi = max(0, soc_next - obj.soc_max);
                vio_soc_lo = max(0, obj.soc_min - soc_next);
                cost = obj.c_coal * p_coal ...
                    + obj.c_batt_cyc * (p_batt_ch + p_batt_dis) ...
                    + obj.c_curt * (p_curt_wind + p_curt_pv) ...
                    + obj.c_dump * p_dump ...
                    + obj.c_h2_unmet * max(0, loadH_t - p_elz);
                reward = -cost;
                laug = -reward ...
                    + lambda_t * r_eq ...
                    + mu_elz_t * vio_elz ...
                    + mu_mutual_t * vio_mutual ...
                    + mu_soc_hi_t * vio_soc_hi ...
                    + mu_soc_lo_t * vio_soc_lo ...
                    + 0.5 * obj.alpha_eq * (r_eq^2) ...
                    + 0.5 * obj.alpha_elz * (vio_elz^2) ...
                    + 0.5 * obj.alpha_mutual * (vio_mutual^2) ...
                    + 0.5 * obj.alpha_soc * (vio_soc_hi^2 + vio_soc_lo^2);
                terms(i) = laug;
            end
        end
    end
end


