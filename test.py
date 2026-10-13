"""Test paired images through BaseModel.test(), save timestep images and metrics.

Loads --epoch from --checkpoints_dir/--name and processes up to --num_test
images. Results and metrics.log are written to --results_dir/--name/phase_epoch.
The model must implement validation_inference(); currently SB is supported.
"""
import os
from itertools import islice
from options.test_options import TestOptions
from data import create_dataset
from models import create_model
from util.visualizer import save_images
from util import html


if __name__ == '__main__':
    opt = TestOptions().parse()  # get test options
    # hard-code some parameters for test
    opt.num_threads = 0   # load test images in the main process
    opt.batch_size = 1    # test code only supports batch_size = 1
    opt.serial_batches = True  # disable data shuffling; comment this line if results on randomly chosen images are needed.
    opt.no_flip = True    # no flip; comment this line if results on flipped images are needed.
    opt.display_id = -1   # no visdom display; the test code saves the results to a HTML file.
    dataset = create_dataset(opt)  # create a dataset given opt.dataset_mode and other options
    model = create_model(opt)      # create a model given opt.model and other options
    model.setup(opt)  # load checkpoint weights before any inference
    model.parallelize()
    # create a webpage for viewing the results
    web_dir = os.path.join(opt.results_dir, opt.name, '{}_{}'.format(opt.phase, opt.epoch))  # define the website directory
    print('creating web directory', web_dir)
    webpage = html.HTML(web_dir, 'Experiment = %s, Phase = %s, Epoch = %s' % (opt.name, opt.phase, opt.epoch))

    processed = 0

    def save_result(batch, visuals):
        global processed
        path_key = 'A_paths' if opt.direction == 'AtoB' else 'B_paths'
        img_path = batch[path_key]
        if processed % 5 == 0:
            print('processing (%04d)-th image... %s' % (processed, img_path))
        save_images(webpage, visuals, img_path, width=opt.display_winsize)
        processed += 1

    # test() handles eval/no_grad and returns metrics for the same saved predictions.
    metrics = model.test(islice(dataset, opt.num_test), result_callback=save_result)
    webpage.save()
    message = ('Test (checkpoint: %s, direction: %s, num_images: %d) '
               'PSNR: %.4f SSIM: %.6f' %
               (opt.epoch, opt.direction, metrics['num_images'],
                metrics['PSNR'], metrics['SSIM']))
    print(message)
    with open(os.path.join(web_dir, 'metrics.log'), 'a', encoding='utf-8') as log_file:
        log_file.write(message + '\n')
