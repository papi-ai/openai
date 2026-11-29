<?php

/*
 * This file is part of PapiAI,
 * A simple but powerful PHP library for building AI agents.
 *
 * (c) Marcello Duarte <marcello.duarte@gmail.com>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */

declare(strict_types=1);

use PapiAI\Core\Contracts\VideoProviderInterface;
use PapiAI\Core\Exception\ProviderException;
use PapiAI\OpenAI\OpenAIProvider;

describe('OpenAIProvider video generation', function () {
    beforeEach(function () {
        $this->provider = new OpenAIProvider('test-api-key');
    });

    it('is still a video provider by type, so code that asks it keeps loading', function () {
        expect($this->provider)->toBeInstanceOf(VideoProviderInterface::class);
    });

    it('no longer claims to generate video', function () {
        expect($this->provider->supportsVideoGeneration())->toBeFalse();
    });

    it('refuses every video call with the reason, before any request', function (Closure $call) {
        expect(fn () => $call($this->provider))->toThrow(
            ProviderException::class,
            'OpenAI shut down Sora and its Videos API on 24 September 2026 and offers no replacement.',
        );
    })->with([
        'generateVideo' => [fn (OpenAIProvider $provider) => $provider->generateVideo('a cat surfing')],
        'startVideo' => [fn (OpenAIProvider $provider) => $provider->startVideo('a cat surfing')],
        'videoStatus' => [fn (OpenAIProvider $provider) => $provider->videoStatus('video_123')],
        'fetchVideo' => [fn (OpenAIProvider $provider) => $provider->fetchVideo('video_123')],
    ]);
});
