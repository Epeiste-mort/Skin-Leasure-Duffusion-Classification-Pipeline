import pytorch_lightning as pl
import torch
import numpy as np
from functools import partial
import math
from tqdm import tqdm

from diffusion_pipe.ldm.diffusionmodules.openaimodel import UNetModel

class UtilFunc():
    @staticmethod
    def set_default(val, d):
        if val is not None:
            return val
        return d()
    
    @staticmethod
    def extract_into_tensor(a, t, x_shape):
        """Берет 1-D тензор a и индексы t, и возвращает тензор того же размера, что и x_shape, где для каждого элемента в t выбирается соответствующее значение из a, и этот выбор расширяется до всех остальных размерностей."""
        b, *_ = t.shape
        out = a.gather(-1, t)
        
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

class DDPM(pl.LightningModule):
    def __init__(self, unet_config, original_elbo_weight, l_simple_weight, loss_type='l2'):
        super().__init__()
        self.model = DiffusionWrapper(unet_config) 
        self.num_timesteps = 1000 # сколько шагов диффузии
        self.learning_rate = 1e-4
        # linear_start и linear_end задают нижнюю и верхнюю границы для beta в расписании шума.
        self.linear_start = 1e-4
        self.linear_end = 2e-2
        self.cosine_s = 8e-3
        self.loss_type = loss_type # тип loss для обучения, может быть 'l1' или 'l2'
        # l1 = sum(|pred - target|), l2 = sum((pred - target)^2)

        self.original_elbo_weight = original_elbo_weight
        self.l_simple_weight = l_simple_weight # вес для простого loss, который измеряет разницу между предсказанным шумом и реальным шумом,
        
        # общий loss = l_simple_weight * simple_loss + original_elbo_weight * vlb_loss

        self.register_schedule(beta_schedule="linear", timesteps=self.num_timesteps)
        
    def register_schedule(self, given_betas=None, beta_schedule="linear", timesteps=1000):
        """Берет расписание шума B и строит все производные коэффициенты alpha, которые нужны для обучения и семплинга.
        Если given_betas не None, то используется он, иначе строится расписание по beta_schedule и timesteps.

        Обозначения:
        - β_t: шум на шаге t
        - α_t = 1 - β_t
        - ᾱ_t = ∏_{s=1..t} α_s
        """
        if given_betas is not None:
            betas = given_betas
        else:
            betas = self.make_beta_schedule(beta_schedule, timesteps)
            
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0) # накопленная произведение альфа, 
        # используется для получения x_t из x_0 и шума, 
        # а также для получения параметров апостериорного распределения
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1]) 
        # alphas_cumprod_prev[t] = alphas_cumprod[t-1], с условием alphas_cumprod_prev[0] = 1

        timesteps, = betas.shape # количество временных шагов, для которых определены бета-значения
        self.num_timesteps = int(timesteps)
        
        to_torch = partial(torch.tensor, dtype=torch.float32)

        # Буферы состояния (не обучаемые параметры):
        self.register_buffer('betas', to_torch(betas))  # β_t
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))  # ᾱ_t
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))  # ᾱ_{t-1}, где первый элемент = 1

        # Коэффициенты для q(x_t | x_0):
        # x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))  # sqrt(ᾱ_t)
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))  # sqrt(1 - ᾱ_t)

        # Коэффициенты для восстановления x_0 из x_t и ε̂:
        # x̂_0 = sqrt(1/ᾱ_t) * x_t - sqrt(1/ᾱ_t - 1) * ε̂
        self.register_buffer('sqrt_recip_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod)))  # sqrt(1 / ᾱ_t)
        self.register_buffer('sqrt_recipm1_alphas_cumprod', to_torch(np.sqrt(1. / alphas_cumprod - 1)))  # sqrt(1 / ᾱ_t - 1)

        # Параметры q(x_{t-1} | x_t, x_0):
        # mean_t = c1_t * x_0 + c2_t * x_t, var_t = beta_tilde
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod) 
        
        self.register_buffer('posterior_variance', to_torch(posterior_variance))  # beta_tilde
        self.register_buffer('posterior_log_variance_clipped', to_torch(np.log(np.maximum(posterior_variance, 1e-20))))  # log(max(beta_tilde, 1e-20))
        self.register_buffer('posterior_mean_coef1', to_torch( 
            betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod)))  # c1_t
        self.register_buffer('posterior_mean_coef2', to_torch(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod)))  # c2_t

        # VLB-коэффициенты для ELBO-части loss, которые зависят от времени и учитывают вклад каждого временного шага в общую ELBO
        lvlb_weights = self.betas ** 2 / (
                2 * self.posterior_variance * to_torch(alphas) * (1 - self.alphas_cumprod))
  
        lvlb_weights[0] = lvlb_weights[1]
        self.register_buffer('lvlb_weights', lvlb_weights, persistent=False) # эти коэффициенты не нужно сохранять в чекпоинте, так как они полностью определяются бета-расписанием и могут быть восстановлены при загрузке модели

    def make_beta_schedule(self, schedule, n_timestep):
        """Тут происходит управление интенсивностью влияния коэффициента B на изображение (затухание и восстановление) и на шум (усиление и уменьшение)."""
        
        if schedule == "linear":
            betas = (
                    torch.linspace(self.linear_start ** 0.5, self.linear_end ** 0.5, n_timestep, dtype=torch.float64) ** 2
            )

        elif schedule == "cosine":
            timesteps = (
                    torch.arange(n_timestep + 1, dtype=torch.float64) / n_timestep + self.cosine_s
            )
            alphas = timesteps / (1 + self.cosine_s) * np.pi / 2
            alphas = torch.cos(alphas).pow(2)
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = np.clip(betas, a_min=0, a_max=0.999)

        elif schedule == "sqrt_linear":
            betas = torch.linspace(self.linear_start, self.linear_end, n_timestep, dtype=torch.float64)
        elif schedule == "sqrt":
            betas = torch.linspace(self.linear_start, self.linear_end, n_timestep, dtype=torch.float64) ** 0.5
        else:
            raise ValueError(f"schedule '{schedule}' unknown.")
        
        return betas.numpy()
    
    def q_sample(self, x_start, t, noise):
        """Получаем x_t из x_0 и шума, используя формулу q(x_t | x_0) = N(x_t; sqrt(alpha_cumprod) * x_0, (1 - alpha_cumprod) * I)."""
        
        noise = UtilFunc.set_default(noise, lambda: torch.randn_like(x_start)) # если шум не задан, генерируем его как тензор того же размера, заполненный нормальным шумом
        # формула для получения x_t из x_0 и шума, соответствует формуле q(x_t | x_0) = N(x_t; sqrt(alpha_cumprod) * x_0, (1 - alpha_cumprod) * I)
        return (UtilFunc.extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                UtilFunc.extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)
    
    class ForwardDiffusion():
        """Класс для прямого прохода диффузии, который используется для обучения модели. 
        Он берет чистые изображения x_start и добавляет к ним шум в соответствии с формулой q(x_t | x_0) = N(x_t; sqrt(alpha_cumprod) * x_0, (1 - alpha_cumprod) * I), 
        чтобы получить зашумленные изображения x_t, которые затем используются для обучения модели предсказывать шум."""
        
        def __init__(self, ddpm):
            self.ddpm = ddpm
    
        def __get_loss(self, pred, target, mean=True):
            """Вычисляет loss между предсказанным шумом и реальным шумом. Тип loss определяется self.loss_type, может быть L1 или L2."""
            if self.ddpm.loss_type == 'l1':
                loss = (target - pred).abs()
                if mean:
                    loss = loss.mean()
            elif self.ddpm.loss_type == 'l2':
                if mean:
                    loss = torch.nn.functional.mse_loss(target, pred)
                else:
                    loss = torch.nn.functional.mse_loss(target, pred, reduction='none')
            else:
                raise NotImplementedError("unknown loss type '{loss_type}'")

            return loss
    
        def __q_sample(self, x_start, t, noise):
            """Получаем x_t из x_0 и шума, используя формулу q(x_t | x_0) = N(x_t; sqrt(alpha_cumprod) * x_0, (1 - alpha_cumprod) * I)."""
            
            noise = UtilFunc.set_default(noise, lambda: torch.randn_like(x_start)) # если шум не задан, генерируем его как тензор того же размера, заполненный нормальным шумом
            # формула для получения x_t из x_0 и шума, соответствует формуле q(x_t | x_0) = N(x_t; sqrt(alpha_cumprod) * x_0, (1 - alpha_cumprod) * I)
            return (UtilFunc.extract_into_tensor(self.ddpm.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
                    UtilFunc.extract_into_tensor(self.ddpm.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

        def __p_losses(self, x_start, t, noise):
            """Вычисляет loss для обучения модели на данном батче изображений x_start и временных шагах t. Если noise не задан, генерирует его как нормальный шум того же размера, что и x_start."""
            
            noise = UtilFunc.set_default(noise, lambda: torch.randn_like(x_start))
            log_prefix = 'train' if self.ddpm.training else 'val'
            loss_dict = {}
            
            x_noisy = self.__q_sample(x_start=x_start, t=t, noise=noise) # прямой проход диффузии: 
            # получаем x_t из x_0 и шума, используя формулу q(x_t | x_0) = N(x_t; sqrt(alpha_cumprod) * x_0, (1 - alpha_cumprod) * I)
            
            model_out = self.ddpm.model(x_noisy, t) # в данном случае предсказываем шум
            
            loss = self.__get_loss(model_out, noise, mean=False).mean(dim=[1, 2, 3]) # вычисляем loss для каждого элемента в батче, усредняя по всем пикселям и каналам, но не по батчу, чтобы сохранить информацию о том, какой временной шаг был для каждого элемента
            loss_dict.update({f'{log_prefix}/loss_simple': loss.mean()})
            
            loss_simple = loss.mean() * self.ddpm.l_simple_weight # простой loss, который измеряет разницу между предсказанным шумом и реальным шумом, взвешенный с помощью self.l_simple_weight
            loss_vlb = (self.ddpm.lvlb_weights[t] * loss).mean() # VLB - variational lower bound, 
            # это взвешенная по времени версия ELBO, которая учитывает вклад каждого временного шага в общую ELBO
            loss_dict.update({f'{log_prefix}/loss_vlb': loss_vlb})
            
            loss = loss_simple + self.ddpm.original_elbo_weight * loss_vlb # общий loss - это взвешенная сумма простого loss и ELBO-части
            loss_dict.update({f'{log_prefix}/loss': loss})
            
            return loss, loss_dict

        def run(self, x_start, t, noise):
            return self.__p_losses(x_start, t, noise)
        
    class BackwardDiffusion():
        """Класс для обратного прохода диффузии, который используется для семплинга новых изображений.
        Он берет зашумленные изображения x_t и восстанавливает из них чистые изображения x_0, проходя по временным шагам от T до 0 и используя предсказания модели."""
        def __init__(self, ddpm):
            self.ddpm = ddpm

        @torch.no_grad()
        def run_from_xt(self, x_t, t_start, return_intermediates=False):
            device = x_t.device
            b = x_t.shape[0]

            img = x_t
            intermediates = [img]

            for i in reversed(range(t_start + 1)):
                if i % 100 == 0:
                    print(f"Img2img sampling timestep {i}/{t_start}...")

                t = torch.full((b,), i, device=device, dtype=torch.long)

                img = self.__p_sample(
                    img,
                    t,
                    clip_denoised=getattr(self.ddpm, 'clip_denoised', True)
                )

                if i % getattr(self.ddpm, 'log_every_t', 100) == 0 or i == 0:
                    intermediates.append(img)

            if return_intermediates:
                return img, intermediates

            return img
            
        @torch.no_grad()
        def __p_sample_loop(self, shape, return_intermediates=False):
            device = self.ddpm.betas.device
            b = shape[0]

            img = torch.randn(shape, device=device)
            intermediates = [img]

            for i in reversed(range(self.ddpm.num_timesteps)):
                if i % 100 == 0:
                    print(f"Sampling timestep {i}/{self.ddpm.num_timesteps - 1}...")

                t = torch.full((b,), i, device=device, dtype=torch.long)

                img = self.__p_sample(
                    img,
                    t,
                    clip_denoised=getattr(self.ddpm, 'clip_denoised', True)
                )

                if i % getattr(self.ddpm, 'log_every_t', 100) == 0 or i == 0:
                    intermediates.append(img)

            if return_intermediates:
                return img, intermediates

            return img
            
        def __predict_start_from_noise(self, x_t, t, noise):
            return (
                UtilFunc.extract_into_tensor(self.ddpm.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t -
                UtilFunc.extract_into_tensor(self.ddpm.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
            )

        def __q_posterior(self, x_start, x_t, t):
            posterior_mean = (
                UtilFunc.extract_into_tensor(self.ddpm.posterior_mean_coef1, t, x_t.shape) * x_start +
                UtilFunc.extract_into_tensor(self.ddpm.posterior_mean_coef2, t, x_t.shape) * x_t
            )
            posterior_variance = UtilFunc.extract_into_tensor(self.ddpm.posterior_variance, t, x_t.shape)
            posterior_log_variance_clipped = UtilFunc.extract_into_tensor(self.ddpm.posterior_log_variance_clipped, t, x_t.shape)
            
            return posterior_mean, posterior_variance, posterior_log_variance_clipped

        def __p_mean_variance(self, x, t, clip_denoised: bool):
            """Получаем предсказание модели для x_t и t, восстанавливаем x_0 из x_t и предсказанного шума, используя формулу 
            x̂_0 = sqrt(1/ᾱ_t) * x_t - sqrt(1/ᾱ_t - 1) * ε̂, и затем вычисляем параметры апостериорного распределения q(x_{t-1} | x_t, x_0)."""
            
            model_out = self.ddpm.model(x, t)
            x_recon = self.__predict_start_from_noise(x, t=t, noise=model_out) # восстанавливаем x_0 из x_t и предсказанного шума, используя формулу x̂_0 = sqrt(1/ᾱ_t) * x_t - sqrt(1/ᾱ_t - 1) * ε̂
            
            if clip_denoised: # ограничиваем восстановленное изображение в диапазоне [-1, 1], так как пиксели обычно нормализуются в этом диапазоне
                x_recon.clamp_(-1., 1.)

            model_mean, posterior_variance, posterior_log_variance = self.__q_posterior(x_start=x_recon, x_t=x, t=t)
            return model_mean, posterior_variance, posterior_log_variance

        @torch.no_grad()
        def __p_sample(self, x, t, clip_denoised=True, repeat_noise=False):
            """Делает один шаг обратной диффузии, восстанавливая изображение из более зашумленного состояния. 
            На последнем шаге t=0 мы не добавляем шум, так как это последний шаг диффузии и мы хотим получить чистое изображение."""
            
            b, *_, device = *x.shape, x.device
            model_mean, _, model_log_variance = self.__p_mean_variance(x=x, t=t, clip_denoised=clip_denoised)
            
            repeat_noise_fn = lambda: torch.randn((1, *x.shape[1:]), device=device).repeat(x.shape[0], *((1,) * (len(x.shape) - 1)))
            noise = lambda: torch.randn(x.shape, device=device)
            noise = repeat_noise_fn() if repeat_noise else noise()
            
            # На последнем шаге t=0 мы не добавляем шум, так как это последний шаг диффузии и мы хотим получить чистое изображение
            nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1))) 
            
            return model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise # добавляем шум, пропорциональный дисперсии, на всех шагах, кроме последнего

        def run(self, shape, return_intermediates):
            return self.__p_sample_loop(shape, return_intermediates=return_intermediates)

    def forward(self, x):
        """Принимает батч изображений x и случайные временные шаги t, и возвращает loss для обучения модели на этих данных."""
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long()
        # создаем случайные временные шаги для каждого элемента в батче, 
        # чтобы обучать модель на разных этапах диффузии
        
        for_diff = self.ForwardDiffusion(self)
        
        return for_diff.run(x, t, noise=None)
    
    def training_step(self, batch, batch_idx):
        x = batch 
        loss, loss_dict = self(x)
        
        self.log_dict(loss_dict, prog_bar=True,
                      logger=True, on_step=True, on_epoch=True)

        self.log("global_step", self.global_step,
                 prog_bar=True, logger=True, on_step=True, on_epoch=False)
        
        lr = self.optimizers().param_groups[0]['lr']
        self.log('lr_abs', lr, prog_bar=True, logger=True, on_step=True, on_epoch=False)

        return loss 

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        x = batch
        loss, loss_dict = self(x)
        
        self.log_dict(loss_dict, prog_bar=False, logger=True, on_step=False, on_epoch=True)
        
    @torch.no_grad()
    def sample_step(self, batch_size=16, return_intermediates=False):
        image_size = self.model.diffusion_model.image_size
        channels = self.model.diffusion_model.in_channels
        
        shape = (batch_size, channels, image_size, image_size) # [B, C, H, W]
        
        back_diff = self.BackwardDiffusion(self)
        
        return back_diff.run(shape, return_intermediates=return_intermediates)
        
    def configure_optimizers(self):
        lr = self.learning_rate
        params = list(self.model.parameters())
        
        opt = torch.optim.AdamW(params, lr=lr) # может попробовать сделать что то c AdamW чтобы он лучше работал с диффузией, 
        # например, добавить weight decay или использовать другой оптимизатор
        
        return opt

class DiffusionWrapper(pl.LightningModule):
    def __init__(self, diff_model_config):
        super().__init__()
        params = diff_model_config.get("params", diff_model_config)
        self.diffusion_model = UNetModel(**params)

    def forward(self, x, t):
        out = self.diffusion_model(x, t)
        
        return out
