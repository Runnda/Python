function main_td3_pd()
%MAIN_TD3_PD 风-光-火-储-氢综合能源系统原始-对偶TD3训练主脚本
%   该脚本遵循任务要求：脚本顶部提供 main 函数，可直接运行 main_td3_pd()
%   相关的 EnvEMS、AgentTD3PD、ReplayBuffer 类定义位于同目录的独立文件中。
%   所有约束、增广拉格朗日与训练流程均在注释中详细说明。

    %% 全局随机种子，保证可重复性
    rng(42);

    fprintf('\n================ 风-光-火-储-氢 TD3+原始-对偶 调度实验 ================\n');

    %% 时间尺度与外部数据
    T = 24 * 7;                             % 训练步长：一周，每小时一个时间步
    fprintf('时间尺度 T = %d (步长 1h)\n', T);

    [wind_cf, pv_cf] = gen_RE_profile(T);   % 风光出力系数 (0~1)
    load = gen_electric_load(T);            % 电力负荷 (MW)
    loadH = gen_h2_load(T);                 % 制氢负荷 (MW 等效)

    %% 装机容量参数（可调，集中打印）
    cap_wind    = 120;   % MW
    cap_pv      = 150;   % MW
    cap_coal    = 200;   % MW (火电)
    cap_batt_p  = 60;    % MW (电池充/放额定功率)
    cap_batt_e  = 240;   % MWh (电池容量)
    cap_elz_p   = 80;    % MW (电解槽额定功率)

    fprintf('\n---- 装机容量参数 ----\n');
    fprintf('cap_wind   = %.2f MW\n', cap_wind);
    fprintf('cap_pv     = %.2f MW\n', cap_pv);
    fprintf('cap_coal   = %.2f MW\n', cap_coal);
    fprintf('cap_batt_p = %.2f MW\n', cap_batt_p);
    fprintf('cap_batt_e = %.2f MWh\n', cap_batt_e);
    fprintf('cap_elz_p  = %.2f MW\n', cap_elz_p);

    %% 电池参数与限制
    eta_ch  = 0.95;
    eta_dis = 0.95;
    soc_min = 0.10 * cap_batt_e;
    soc_max = 0.90 * cap_batt_e;

    fprintf('\n---- 电池效率与SOC边界 ----\n');
    fprintf('eta_ch  = %.3f\n', eta_ch);
    fprintf('eta_dis = %.3f\n', eta_dis);
    fprintf('soc_min = %.2f MWh\n', soc_min);
    fprintf('soc_max = %.2f MWh\n', soc_max);

    %% 奖励函数成本参数
    c_coal     = 30;
    c_batt_cyc = 2;
    c_curt     = 10;
    c_dump     = 50;
    c_h2_unmet = 100;

    fprintf('\n---- 成本权重 ----\n');
    fprintf('c_coal     = %.2f 元/MWh\n', c_coal);
    fprintf('c_batt_cyc = %.2f 元/MWh\n', c_batt_cyc);
    fprintf('c_curt     = %.2f 元/MWh\n', c_curt);
    fprintf('c_dump     = %.2f 元/MWh\n', c_dump);
    fprintf('c_h2_unmet = %.2f 元/MWh\n', c_h2_unmet);

    %% TD3 及原始-对偶超参数
    gamma = 0.99;
    tau = 0.005;
    actor_lr = 1e-3;
    critic_lr = 1e-3;
    policy_delay = 2;
    target_policy_noise = 0.1;
    noise_clip = 0.2;
    buffer_size = 2e5;
    batch_size = 256;
    warmup_steps = 1000;
    MaxEpisodes = 200;
    grad_steps_per_step = 1;

    alpha_eq = 10;
    alpha_elz = 10;
    alpha_mutual = 10;
    alpha_soc = 10;

    rho_eq = 0.01;
    rho_elz = 0.01;
    rho_mutual = 0.01;
    rho_soc = 0.01;

    fprintf('\n---- TD3 & 原始-对偶超参数 ----\n');
    fprintf('gamma = %.3f, tau = %.4f\n', gamma, tau);
    fprintf('actor_lr = %.1e, critic_lr = %.1e\n', actor_lr, critic_lr);
    fprintf('policy_delay = %d, target_policy_noise = %.2f, noise_clip = %.2f\n', ...
        policy_delay, target_policy_noise, noise_clip);
    fprintf('buffer_size = %d, batch_size = %d, warmup_steps = %d\n', ...
        buffer_size, batch_size, warmup_steps);
    fprintf('MaxEpisodes = %d, grad_steps_per_step = %d\n', MaxEpisodes, grad_steps_per_step);
    fprintf('alpha_eq = %.1f, alpha_elz = %.1f, alpha_mutual = %.1f, alpha_soc = %.1f\n', ...
        alpha_eq, alpha_elz, alpha_mutual, alpha_soc);
    fprintf('rho_eq = %.3f, rho_elz = %.3f, rho_mutual = %.3f, rho_soc = %.3f\n', ...
        rho_eq, rho_elz, rho_mutual, rho_soc);

    %% 创建环境与智能体
    env = EnvEMS(T, wind_cf, pv_cf, load, loadH, ...
        cap_wind, cap_pv, cap_coal, cap_batt_p, cap_batt_e, cap_elz_p, ...
        eta_ch, eta_dis, soc_min, soc_max, ...
        c_coal, c_batt_cyc, c_curt, c_dump, c_h2_unmet, ...
        alpha_eq, alpha_elz, alpha_mutual, alpha_soc, ...
        rho_eq, rho_elz, rho_mutual, rho_soc);

    state_dim = env.getStateDim();
    action_dim = env.getActionDim();

    agent = AgentTD3PD(state_dim, action_dim, ...
        env.getActionBounds(), gamma, tau, actor_lr, critic_lr, ...
        policy_delay, target_policy_noise, noise_clip, batch_size);

    buffer = ReplayBuffer(state_dim, action_dim, buffer_size);

    %% 训练循环
    fprintf('\n================ 开始训练 ================\n');
    total_steps = 0;
    episode_rewards = zeros(MaxEpisodes,1);
    figs_dir = fullfile(pwd, 'figs');
    if ~exist(figs_dir, 'dir')
        mkdir(figs_dir);
    end

    for episode = 1:MaxEpisodes
        env.resetEpisode();
        state = env.getState();
        episode_reward = 0;
        episode_cost = 0;
        residual_record = zeros(T,1);
        vio_elz_record = zeros(T,1);
        vio_mutual_record = zeros(T,1);
        vio_soc_hi_record = zeros(T,1);
        vio_soc_lo_record = zeros(T,1);
        cost_record = zeros(T,1);

        action_log = zeros(T, action_dim);
        state_log = zeros(T, state_dim);
        lambda_log = zeros(T,1);
        mu_elz_log = zeros(T,1);
        mu_mutual_log = zeros(T,1);
        mu_soc_hi_log = zeros(T,1);
        mu_soc_lo_log = zeros(T,1);
        laug_log = zeros(T,1);
        dump_log = zeros(T,1);
        h2_unmet_log = zeros(T,1);

        for t = 1:T
            total_steps = total_steps + 1;
            noise = max(0.1, 1.0 - episode/MaxEpisodes) * randn(1, action_dim);
            if total_steps <= warmup_steps
                raw_action = env.sampleRandomAction();
            else
                raw_action = agent.selectAction(state);
            end
            action = raw_action + noise;
            [next_state, reward_t, info] = env.step(action);

            buffer.add(state, action, reward_t, next_state, info.done, ...
                info.r_eq, info.violation_vec, info.dual_vec, info.l_aug);

            state_log(t,:) = state;
            action_log(t,:) = info.action_applied;
            lambda_log(t) = info.lambda;
            mu_elz_log(t) = info.mu_elz;
            mu_mutual_log(t) = info.mu_mutual;
            mu_soc_hi_log(t) = info.mu_soc_hi;
            mu_soc_lo_log(t) = info.mu_soc_lo;
            laug_log(t) = info.l_aug;
            dump_log(t) = info.p_dump;
            h2_unmet_log(t) = info.h2_unmet;

            residual_record(t) = abs(info.r_eq);
            vio_elz_record(t) = info.violation_vec(1);
            vio_mutual_record(t) = info.violation_vec(2);
            vio_soc_hi_record(t) = info.violation_vec(3);
            vio_soc_lo_record(t) = info.violation_vec(4);
            cost_record(t) = info.cost;

            episode_reward = episode_reward + reward_t;
            episode_cost = episode_cost + info.cost;

            state = next_state;

            if total_steps > warmup_steps && buffer.size >= batch_size
                for g = 1:grad_steps_per_step
                    batch = buffer.sample(batch_size);
                    agent.updateCritics(batch, env);
                    if mod(agent.getUpdateStep(), policy_delay) == 0
                        agent.updateActorWithAugmented(batch, env);
                        agent.softUpdateTargets();
                    end
                end
            end
        end

        env.dualUpdateEpochEnd();
        episode_rewards(episode) = episode_reward;

        % 约束满足率与统计
        eq_violation_rate = mean(residual_record < 1e-3) * 100;
        elz_violation_rate = mean(vio_elz_record < 1e-3) * 100;
        mutual_violation_rate = mean(vio_mutual_record < 1e-3) * 100;
        soc_hi_violation_rate = mean(vio_soc_hi_record < 1e-3) * 100;
        soc_lo_violation_rate = mean(vio_soc_lo_record < 1e-3) * 100;

        fprintf('\nEpisode %3d | Reward: %.2f | Avg cost: %.2f\n', ...
            episode, episode_reward, episode_cost / T);
        fprintf('  平均|r_eq|: %.4f, 最大|r_eq|: %.4f, 满足率: %.1f%%\n', ...
            mean(residual_record), max(residual_record), eq_violation_rate);
        fprintf('  电解槽来源约束平均违约: %.4f, 满足率: %.1f%%\n', ...
            mean(vio_elz_record), elz_violation_rate);
        fprintf('  电池互斥平均违约: %.4f, 满足率: %.1f%%\n', ...
            mean(vio_mutual_record), mutual_violation_rate);
        fprintf('  SOC上界平均违约: %.4f, 满足率: %.1f%%\n', ...
            mean(vio_soc_hi_record), soc_hi_violation_rate);
        fprintf('  SOC下界平均违约: %.4f, 满足率: %.1f%%\n', ...
            mean(vio_soc_lo_record), soc_lo_violation_rate);
        fprintf('  对偶变量均值: mean(lambda)=%.3f, mean(mu_elz)=%.3f, mean(mu_mutual)=%.3f, mean(mu_soc_hi)=%.3f, mean(mu_soc_lo)=%.3f\n', ...
            mean(lambda_log), mean(mu_elz_log), mean(mu_mutual_log), mean(mu_soc_hi_log), mean(mu_soc_lo_log));
        fprintf('  弃电(p_dump)占比: %.1f%%, 制氢未满足占比: %.1f%%\n', ...
            mean(dump_log > 1e-3) * 100, mean(h2_unmet_log > 1e-3) * 100);

        % 打印代表时间步快照
        snapshot_idx = [12, 24, 48];
        for idx = snapshot_idx
            if idx <= T
                snap = env.getSnapshot(idx);
                fprintf('    t=%d: wind=%.2f, pv=%.2f, coal=%.2f, batt_ch=%.2f, batt_dis=%.2f, elz=%.2f, soc=%.2f, r_eq=%.4f, vio_elz=%.4f, vio_mutual=%.4f, lambda=%.3f, mu_elz=%.3f, mu_mutual=%.3f\n', ...
                    idx, snap.p_wind, snap.p_pv, snap.p_coal, snap.p_batt_ch, snap.p_batt_dis, snap.p_elz, snap.soc, snap.r_eq, snap.vio_elz, snap.vio_mutual, snap.lambda, snap.mu_elz, snap.mu_mutual);
            end
        end

        % 绘图
        episode_dir = fullfile(figs_dir, sprintf('episode_%03d', episode));
        if ~exist(episode_dir, 'dir')
            mkdir(episode_dir);
        end
        env.plotEpisodeTrajectories(episode_dir, episode, state_log, action_log, ...
            residual_record, vio_elz_record, vio_mutual_record, ...
            vio_soc_hi_record, vio_soc_lo_record, lambda_log, mu_elz_log, ...
            mu_mutual_log, mu_soc_hi_log, mu_soc_lo_log, laug_log);
    end

    %% 训练结束汇总
    fprintf('\n================ 训练结束统计 ================\n');
    fprintf('平均回合奖励: %.2f\n', mean(episode_rewards));
    fprintf('最终对偶变量 (均值) : lambda=%.3f, mu_elz=%.3f, mu_mutual=%.3f, mu_soc_hi=%.3f, mu_soc_lo=%.3f\n', ...
        mean(env.lambda_history), mean(env.mu_elz_history), mean(env.mu_mutual_history), ...
        mean(env.mu_soc_hi_history), mean(env.mu_soc_lo_history));
    fprintf('增广系数 alpha_eq=%.1f, alpha_elz=%.1f, alpha_mutual=%.1f, alpha_soc=%.1f\n', ...
        alpha_eq, alpha_elz, alpha_mutual, alpha_soc);
    fprintf('对偶步长 rho_eq=%.3f, rho_elz=%.3f, rho_mutual=%.3f, rho_soc=%.3f\n', ...
        rho_eq, rho_elz, rho_mutual, rho_soc);
    fprintf('请在 figs/ 目录查看各回合的出力与约束残差曲线。\n');
end
